# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""One hidden-tool lifecycle shared by native model protocol adapters."""

import asyncio
import sys
import time

import orjson

from . import clm, clm_budget
from .blocks import block
from .clm_cli import codex_replayed_output
from .compaction import cut_messages
from .kernel import Budget
from .notices import tool_tail
from .observe import degrade
from .protocols import SSEDecoder, replays_reasoning, strip_thinking, usage_of
from .records import RecordKind as K
from .tool_catalog import notice_head
from .tool_protocols import reply_chain, tool_protocol
from .tool_protocols.common import PREFIX, ToolLoopError, ToolRound, add_usage
from .windows import ALONE, NEW_CONTEXT, window_number

REFUSED = "OpenViking tools are unavailable for the rest of this request; continue without them."
STREAM_ERROR_MESSAGE = "Model stream failed"
# Transport failures of the model provider; a stream error event carries them as its type.
TRANSPORT_REASONS = {"upstream_timeout", "upstream_disconnected", "upstream_unreachable"}


def added_tokens(value):
    # Client history, schemas and images never consume the continuation budget.
    return (len(orjson.dumps(value)) + 2) // 3


def public_stream_error(value):
    """An upstream error restricted to protocol-level fields."""
    event: dict[str, object] = {"type": "error"}
    for key in ("code", "message"):
        if isinstance(value.get(key), str):
            event[key] = value[key]
    detail = value.get("error")
    if isinstance(detail, dict):
        safe_detail = {
            key: detail[key]
            for key in ("type", "code", "message")
            if isinstance(detail.get(key), str)
        }
        safe_detail.setdefault("message", STREAM_ERROR_MESSAGE)
        event["error"] = safe_detail
    elif "message" not in event:
        event["message"] = STREAM_ERROR_MESSAGE
    return event


class HiddenToolLoop:
    def __init__(self, prepared, executor, store, capture, saver=None):
        """``saver`` is the kernel's capture pipeline; without one a cut is not saved early."""
        self.prepared, self.executor, self.store, self.capture = prepared, executor, store, capture
        self.saver = saver
        self.protocol = prepared.protocol
        self.adapter = tool_protocol(self.protocol)(prepared.body)
        self.body = {
            **prepared.body,
            self.adapter.field: list(self.adapter.messages(prepared.body)),
        }
        self.policy = prepared.root["policy"]
        self.clm = clm.mode(prepared) == "tool"
        self.cli = prepared.live_context_cli if self.policy.get("clm") else None
        self.clm_edits = 0
        self.clm_changed = False
        self.clm_mixed_reply = False
        self.clm_mixed_results = None
        self.clm_private = []
        # A request without gateway tools comes here only to show the recall notice: every
        # call is the client's, nothing runs, and the reply takes as long as it takes.
        self.allowed = executor.allowed if prepared.tools_active else set()
        seconds = self.policy.get("tool_total_seconds")
        self.budget = Budget(seconds if prepared.tools_active else 0)
        self.adapter.lead_with(prepared.reply_lead)
        self.transcript, self.usage, self.counted = [], {}, {}
        self.final, self.hidden, self.window = None, False, None
        self.rounds, self.token_cost, self.refused = 0, 0, False
        self.round = ToolRound([], [], {}, False)
        self.observe_upstream = None
        self.upstream_adapter = self.adapter
        self.failed_response = None
        self.upstream_failed = False

    async def read(self, response):
        error = None
        try:
            async for event in self.read_round(response):
                yield event
        except BaseException as failure:
            error = failure
            self.failed_response = response
            self.upstream_failed = True
            raise
        finally:
            if self.observe_upstream and error is None:
                self.observe_upstream(self.upstream_adapter, response, None)

    async def read_round(self, response):
        adapter = self.adapter
        adapter.begin()
        self.upstream_adapter = adapter
        if response.status >= 300:
            raise ToolLoopError(
                "Model upstream rejected a tool continuation",
                response.status,
                await response.read(),
                dict(response.headers),
                code="upstream_error",
            )
        if response.headers.get("content-encoding"):
            raise ToolLoopError("Compressed tool responses are unsupported")
        if self.clm:
            async for event in self.read_clm(response):
                yield event
            response.close()
            return
        if not self.body.get("stream"):
            adapter.load(orjson.loads(await response.read()))
        else:
            if "text/event-stream" not in response.headers.get("content-type", ""):
                raise ToolLoopError("Expected an event stream")
            decoder, received = SSEDecoder(), 0
            async for chunk in response.content.iter_any():
                received += len(chunk)
                if received > 64 * 1024 * 1024:
                    raise ToolLoopError(
                        "Model stream exceeds tool response budget", code="tool_loop_limit"
                    )
                # Events that arrive together leave in one write, any before a failure included.
                events = []
                try:
                    events.extend(self.decode(decoder, chunk))
                finally:
                    if events:
                        yield b"".join(events)
            if decoder.buffer.strip():
                raise ToolLoopError(
                    "Incomplete model event stream", code="tool_upstream_incomplete"
                )
        self.round = adapter.end()
        response.close()

    async def read_clm(self, response):
        """Classify a complete round before publishing *any* of its text/reasoning.

        A private edit can be announced after arbitrary text deltas. Buffering a
        round is necessary to keep that text out of the client's native history.
        """
        probe = tool_protocol(self.protocol)(self.body)
        probe.begin()
        self.upstream_adapter = probe
        events = []
        if not self.body.get("stream"):
            chunks, received = [], 0
            async for chunk in response.content.iter_any():
                received += len(chunk)
                if received > 64 * 1024 * 1024:
                    raise ToolLoopError(
                        "Model response exceeds CLM buffer limit", code="tool_loop_limit"
                    )
                chunks.append(chunk)
            value = orjson.loads(b"".join(chunks))
            probe.load(value)
        else:
            if "text/event-stream" not in response.headers.get("content-type", ""):
                raise ToolLoopError("Expected an event stream")
            decoder, received = SSEDecoder(), 0
            async for chunk in response.content.iter_any():
                received += len(chunk)
                if received > 64 * 1024 * 1024:
                    raise ToolLoopError(
                        "Model stream exceeds CLM buffer limit", code="tool_loop_limit"
                    )
                for frame in decoder.feed(chunk):
                    value = decoder.data(frame)
                    if value is None:
                        continue
                    if "error" in value or value.get("type") == "error":
                        raise ToolLoopError(
                            STREAM_ERROR_MESSAGE,
                            event=public_stream_error(value),
                            code="tool_upstream_stream_error",
                        )
                    probe.accumulate(value)
                    events.append(value)
            if decoder.buffer.strip():
                raise ToolLoopError(
                    "Incomplete model event stream", code="tool_upstream_incomplete"
                )
        result = probe.end()
        if result.calls and all(clm.is_context_call(c) for c in result.calls):
            self.round = result
            return
        if self.body.get("stream"):
            for value in events:
                for event in self.adapter.event(value):
                    yield self.adapter.encode(event)
        else:
            self.adapter.load(value)
        self.round = self.adapter.end()

    async def save_working_context(self, text):
        with self.budget.paused():
            await self.prepared.save_working_context(text)

    async def execute_clm(self, calls, closed, *, client_calls=False):
        results = []
        changed = False
        if self.clm_edits > self.policy.get("clm_max_rounds", 4):
            raise ToolLoopError("Model exceeded the context edit limit", code="tool_loop_limit")
        self.clm_edits += 1
        field = self.adapter.field
        private = {id(message) for message in self.clm_private}
        edit_body = {
            **self.body,
            field: [message for message in self.body[field] if id(message) not in private],
        }
        for call in calls:
            result = {"role": "tool", "tool_call_id": call["id"]}
            if call.get("custom"):
                result["custom"] = True
            try:
                if closed or self.clm_edits > self.policy.get("clm_max_rounds", 4):
                    raise ValueError(
                        "Context edit limit reached; continue the task without editing."
                    )
                if len(calls) > 1:
                    raise ValueError(
                        "Use one context tool call per response; batch edits in its edits array."
                    )
                candidate, content = await clm.edit(
                    edit_body,
                    self.protocol,
                    orjson.loads(call["function"]["arguments"]),
                    self.policy,
                    self.prepared.context_window,
                    save=self.save_working_context if self.prepared.save_working_context else None,
                )
                if candidate is not None:
                    self.body[field] = candidate
                    self.clm_changed = changed = True
                    self.prepared.clm_rollbacks = 0
                result.update(content=content, failed=False)
            except (ValueError, TypeError) as error:
                result.update(content=str(error), failed=True)
            results.append(result)
            self.token_cost += added_tokens(result)
        receipt = "\n".join(result["content"] for result in results)
        results = self.adapter.results(results)
        self.transcript.extend(results)
        if changed:
            # This response was generated against the OLD prefix. Its native reasoning
            # must not be reused with the edited prefix (signatures/opaque KV binding).
            message = {"role": "user", "content": "[Internal context editing result] " + receipt}
            self.body[field].append(message)
            self.clm_private = [message]
            self.clm_mixed_reply = client_calls
        elif client_calls:
            self.clm_mixed_results = results
        else:
            exchange = [*self.round.output, *results]
            self.body[field].extend(exchange)
            # Reads and receipts guide the model without becoming part of the file it edits.
            self.clm_private.extend(exchange)
        self.rounds += 1
        self.hidden = True
        self.prepared.metrics.update(
            clm_edits=self.clm_edits,
            clm_changed=self.clm_changed,
            hidden_rounds=self.rounds,
            hidden_added_tokens=self.token_cost,
        )

    def decode(self, decoder, chunk):
        """Client bytes for the upstream events ``chunk`` completes."""
        for frame in decoder.feed(chunk):
            value = decoder.data(frame)
            if value is None:
                continue
            if "error" in value or value.get("type") == "error":
                self.adapter.accumulate(value)
                raise ToolLoopError(
                    STREAM_ERROR_MESSAGE,
                    event=public_stream_error(value),
                    code="tool_upstream_stream_error",
                )
            for event in self.adapter.event(value):
                yield self.adapter.encode(event)

    def observe(self):
        self.transcript.extend(self.round.output)
        add_usage(self.usage, self.round.usage)
        normalized = usage_of({"usage": self.round.usage}, self.adapter.usage_excludes_cache)
        if self.policy.get("clm") and not normalized["input_tokens"]:
            self.prepared.clm_sent_prefix = {}
        if normalized["input_tokens"]:
            # The latest round measures the window best; native tools read it here.
            self.capture.context_usage = normalized
            if self.prepared.clm_sent_prefix:
                self.prepared.clm_measurement = {
                    **self.prepared.clm_sent_prefix,
                    "input_tokens": normalized["input_tokens"],
                }
            self.prepared.context_tokens = normalized["input_tokens"] + normalized["output_tokens"]
        if self.rounds:
            self.token_cost += normalized["output_tokens"] or added_tokens(self.round.output)
            self.prepared.metrics["hidden_upstream_calls"] = self.rounds
        prefix = "hidden_upstream_" if self.rounds else "first_upstream_"
        for key, value in normalized.items():
            self.prepared.metrics[prefix + key] = self.prepared.metrics.get(prefix + key, 0) + value
            if self.round.usage:
                # Rounds may report usage in different forms, so the log sums them read one by one.
                self.counted[key] = self.counted.get(key, 0) + value

    def stream(self, events):
        # Adapters update visible history either way; only streams send events.
        return [self.adapter.encode(e) for e in events] if self.body.get("stream") else []

    async def execute(self, calls, *, client_calls=False):
        """Run gateway-owned calls, yielding the visible notice for each one.

        In a closed request, or once rounds or tokens run out, the calls are refused so
        the model goes on with the client's tools; calling again right after a refused
        round ends the request.
        """
        budget = self.policy.get("tool_total_tokens") or float("inf")
        rounds = self.policy.get("tool_max_rounds") or float("inf")
        closed = (
            self.prepared.tools_closed
            or self.adapter.tool_choice(self.body) == "none"
            or self.rounds >= rounds
            or self.token_cost >= budget
        )
        if closed and self.refused:
            raise ToolLoopError(
                "Model exceeded the hidden tool round limit", code="tool_loop_limit"
            )
        self.refused = closed
        if not self.rounds:
            self.token_cost += added_tokens(calls)
        if self.clm and all(clm.is_context_call(c) for c in calls):
            await self.execute_clm(calls, closed, client_calls=client_calls)
            return
        show = self.policy.get("show_tool_calls", True)
        events = self.adapter.open_notice() if show else []
        results, window = [], None
        # A new window replaces the whole context, so it cannot share a round.
        crowded = len(self.round.calls) > 1 and any(
            call["function"]["name"] == NEW_CONTEXT for call in calls
        )
        for call in calls:
            skipped = closed or self.token_cost >= budget
            if show:
                # The head streams before a slow call runs; its outcome follows.
                events.extend(self.adapter.notice("\n\n" + notice_head(call)))
                for event in self.stream(events):
                    yield event
            if self.clm and clm.is_context_call(call):
                result = {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "failed": True,
                    "content": "Retry this context edit separately from other Gateway tools.",
                    **({"custom": True} if call.get("custom") else {}),
                }
            elif skipped:
                result = {"role": "tool", "tool_call_id": call["id"], "content": REFUSED}
            elif crowded:
                result = {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": ALONE,
                    "failed": True,
                }
            else:
                result = await self.executor.execute(call)
            window = result.pop("cut", window)
            if show:
                events = self.adapter.notice(tool_tail(result.get("failed", False), skipped))
            results.append(result)
            self.token_cost += added_tokens(result)
        if show:
            events.extend([*self.adapter.notice("\n\n"), *self.adapter.close_notice()])
            for event in self.stream(events):
                yield event
        if window:
            self.reset(*window)
            # Later rounds of this request may search the part the cut replaced.
            if self.saver:
                await self.saver.save_cut(self.prepared, self.executor.credential, window[0])
        else:
            results = self.adapter.results(results)
            self.transcript.extend(results)
            self.body[self.adapter.field].extend([*self.round.output, *results])
        self.rounds += 1
        self.hidden = True
        self.prepared.metrics.update(hidden_rounds=self.rounds, hidden_added_tokens=self.token_cost)
        if self.token_cost >= budget:
            self.prepared.metrics["tool_stop_reason"] = "token_budget"

    def reset(self, anchor, value):
        """Continue in the window the model started, cut the way the next request replays it."""
        start, chain = self.adapter.messages(self.prepared.body), self.prepared.capture_chain
        # Only system and developer messages follow the anchor in this request's body.
        index = (
            self.prepared.body_chain.index(anchor)
            if self.prepared.step_start
            else len(start) - len(chain) + chain.index(anchor)
        )
        self.body[self.adapter.field] = cut_messages(start, index, value["text"])
        self.transcript, self.window = [], (anchor, value)
        # Later native calls see the cut the way the next request replays it.
        self.prepared.records[K.REPLACEMENT, anchor] = value
        self.prepared.metrics.update(window=window_number(self.prepared), window_reset=True)

    async def persist(self, *, cli_prefix=None):
        # The next request strips the recall notice before matching, so the anchor,
        # the visible count and the replaced span all go without it.
        visible = self.adapter.strip_lead(self.adapter.visible)
        anchor = reply_chain(self.prepared, visible)[-1] if visible else ""
        if self.window:
            # new_context refuses an anchor whose cut this request applies, so only a
            # concurrent request can have stored another header here first.
            await self.store.replay.put(
                self.prepared.scope, self.prepared.session, K.REPLACEMENT, *self.window
            )
        tier_changed = (self.clm or self.cli) and self.prepared.clm_nudge_tier != clm.previous_tier(
            self.prepared
        )
        if anchor and (self.cli or tier_changed):
            anchors = [anchor]
            dropped, _ = self.adapter.split_reasoning(visible)
            if dropped and dropped is not visible:
                other = reply_chain(self.prepared, dropped)[-1]
                if other != anchor:
                    anchors.append(other)
            if cli_prefix is not None and self.protocol == "responses":
                # Codex omits transport metadata when returning the shell result.
                # Keep the full branch prefix, tool call identity and input in the match.
                replayed = codex_replayed_output(visible)
                client_anchor = reply_chain(self.prepared, replayed)[-1]
                if client_anchor not in anchors:
                    anchors.append(client_anchor)
            for endpoint in anchors:
                if tier_changed:
                    await self.store.replay.put(
                        self.prepared.scope,
                        self.prepared.session,
                        K.CLM_NUDGE_STATE,
                        endpoint,
                        {"tier": self.prepared.clm_nudge_tier},
                    )
                if self.cli:
                    await self.store.replay.put(
                        self.prepared.scope,
                        self.prepared.session,
                        K.CLM_CLI_STATUS,
                        endpoint,
                        self.prepared.clm_status,
                    )
            if cli_prefix is not None:
                messages = self.body[self.adapter.field]
                tail = messages[len(cli_prefix) :] or visible
                try:
                    with self.budget.paused():
                        await self.cli.open(
                            self.prepared,
                            {**self.body, self.adapter.field: cli_prefix},
                            tail,
                            tuple(anchors),
                            visible=visible if self.protocol == "responses" else None,
                        )
                except ValueError:
                    degrade(self.prepared.metrics, "working_set_write_failed", primary=False)
        changed = self.clm_changed or self.prepared.clm_budget_changed
        if changed and anchor:
            output = self.round.output
            if self.clm_mixed_reply:
                output = strip_thinking([m for m in visible if m.get("type") != "reasoning"])
            elif self.clm_mixed_results is not None:
                output = [*output, *self.clm_mixed_results]
            history = self.body[self.adapter.field]
            if output and any(m is output[0] for m in history):
                output = []
            value = clm.snapshot(
                [*history, *output],
                self.prepared.upstream["id"],
            )
            kind = K.CLM_VIEW if self.clm_changed else K.CLM_BUDGET_VIEW
            value["budget_retries"] = self.prepared.clm_rollbacks
            await self.store.replay.put(
                self.prepared.scope, self.prepared.session, kind, anchor, value
            )
            dropped, _ = self.adapter.split_reasoning(visible)
            if dropped and dropped is not visible:
                other = reply_chain(self.prepared, dropped)[-1]
                await self.store.replay.put(
                    self.prepared.scope, self.prepared.session, kind, other, value
                )
        if self.hidden and anchor and not changed:
            value = {
                "messages": self.transcript,
                "visible_count": len(visible),
                "upstream_id": self.prepared.root["upstream_id"],
            }
            await self.store.replay.put(
                self.prepared.scope, self.prepared.session, K.HIDDEN, anchor, value
            )
            # A client that drops reasoning items resends the reply at another anchor,
            # which relaying recorded as the same reply; the transcript replaces it there too.
            dropped, _ = self.adapter.split_reasoning(visible)
            if dropped is not visible and replays_reasoning(self.prepared.upstream):
                other = reply_chain(self.prepared, dropped)[-1]
                if dropped and other:
                    await self.store.replay.put(
                        self.prepared.scope,
                        self.prepared.session,
                        K.HIDDEN,
                        other,
                        {**value, "visible_count": len(dropped)},
                    )
        elif self.hidden and not anchor:
            degrade(self.prepared.metrics, "hidden_reply_without_anchor")
        self.final = self.adapter.final(self.usage)
        # The combined reply reads like any relayed one: calls left for the client
        # hand the turn off, and the continuation that ends it is captured.
        self.capture.nonstream(self.final)
        self.capture.usage = self.counted or self.capture.usage
        self.prepared.metrics["hidden_rounds"] = self.rounds
        if self.prepared.step_views and self.hidden:
            messages = self.body[self.adapter.field]
            output = self.round.output
            if self.clm_changed and self.clm_mixed_reply:
                output = strip_thinking([m for m in visible if m.get("type") != "reasoning"])
            elif self.clm_mixed_results is not None:
                output = [*output, *self.clm_mixed_results]
            # A response that calls both kinds of tools is already in the model history
            # with the gateway results; the next client request contributes its results.
            if self.round.output and any(m is self.round.output[0] for m in messages):
                output = []
            self.prepared.step_model_history = [*messages, *output]

    def error(self, error: Exception) -> bytes:
        code = getattr(error, "code", None)
        if isinstance(error, ToolLoopError) and error.event is not None:
            events = self.adapter.upstream_error(error.event)
        elif code in TRANSPORT_REASONS or code == clm_budget.EXHAUSTED:
            # A provider failure is named by its reason, as on a stream without tools.
            events = self.adapter.error(str(error), kind=code)
        else:
            events = self.adapter.error(str(error))
        return b"".join(self.adapter.encode(event) for event in events)

    async def run(self, response, send):
        """Publish the terminal event only after the exact transcript is durable."""
        limit = self.budget.limit()
        try:
            async with limit:
                while True:
                    async for event in self.read(response):
                        yield event
                    self.observe()
                    owned, client = [], []
                    for call in self.round.calls:
                        if not self.prepared.tools_active:
                            # Every call is the client's, whatever its shape: a Chat custom
                            # tool call has no `function` (such tools keep gateway tools out).
                            client.append(call)
                            continue
                        if self.clm and clm.is_context_call(call):
                            owned.append(call)
                            continue
                        name = call.get("function", {}).get("name", "")
                        if name.startswith(PREFIX) and name not in self.allowed:
                            raise ToolLoopError(
                                "Model called an unavailable gateway tool", code="tool_call_invalid"
                            )
                        (owned if name in self.allowed else client).append(call)
                    cli_prefix = (
                        list(self.body[self.adapter.field])
                        if self.cli
                        and self.round.tool_stop
                        and any(clm.shell_tool(c) for c in client)
                        else None
                    )
                    if owned:
                        if not self.round.tool_stop:
                            raise ToolLoopError(
                                "Gateway tool call has an invalid stop reason",
                                code="tool_call_invalid",
                            )
                        async for event in self.execute(owned, client_calls=bool(client)):
                            yield event
                    call_events = self.stream(self.adapter.publish_calls(client))
                    if self.cli and (client or not owned):
                        await self.persist(cli_prefix=cli_prefix)
                    for event in call_events:
                        yield event
                    if client or not owned:
                        if not self.cli:
                            await self.persist()
                        if self.body.get("stream"):
                            for event in self.adapter.terminal(self.final):
                                yield self.adapter.encode(event)
                        return
                    remaining = self.budget.deadline and max(0.01, self.budget.deadline - time.monotonic())
                    if self.policy.get("clm"):
                        before = self.body[self.adapter.field]
                        if (
                            (self.clm or self.cli)
                            and before
                            and self.adapter.accepts_context(before[-1])
                        ):
                            counter = clm_budget.InputSize(
                                self.body,
                                self.adapter.field,
                                self.prepared.upstream["id"],
                                self.prepared.clm_measurement,
                            )
                            used, _ = await asyncio.to_thread(counter.measure, before)
                            advice = await clm.turn_nudge(self.prepared, before, used)
                            if advice:
                                self.adapter.append_context(
                                    before[-1], block("gateway-clm", advice)
                                )
                        if await clm_budget.enforce(self.prepared, self.body) and self.clm_private:
                            after = self.body[self.adapter.field]
                            private = {id(m) for m in self.clm_private}
                            # Clipping replaces results in place order and adds one user notice.
                            # Rollback retains the original objects of the surviving exchanges.
                            if len(after) == len(before) + 1:
                                self.clm_private = [
                                    after[i] for i, m in enumerate(before) if id(m) in private
                                ]
                            else:
                                self.clm_private = [m for m in after if id(m) in private]
                    try:
                        response = await send(self.body, remaining)
                    except BaseException:
                        self.upstream_failed = True
                        self.failed_response = None
                        self.adapter.begin()
                        raise
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise ToolLoopError("Invalid model tool response") from error
        except asyncio.TimeoutError as error:
            # The upstream's own wait can run out before the loop's deadline. The clock
            # decides, not only the flag: on Python 3.10 an inner timer that fired at the
            # same time turns the cancellation into a TimeoutError and the flag stays unset.
            reached = self.budget.deadline is not None and time.monotonic() >= self.budget.deadline
            if not (limit.expired or reached):
                raise ToolLoopError(
                    "Model upstream did not answer in time", 504, code="upstream_timeout"
                ) from error
            raise ToolLoopError(
                "Hidden tool request timed out", 504, code="tool_loop_timeout"
            ) from error
        finally:
            if self.observe_upstream and self.upstream_failed:
                self.observe_upstream(
                    self.upstream_adapter, self.failed_response, sys.exc_info()[1]
                )
                self.failed_response = None
                self.upstream_failed = False
            response.close()
