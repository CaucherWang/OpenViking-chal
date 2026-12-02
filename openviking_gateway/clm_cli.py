# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Apply edits made through the regular OV filesystem on a shell continuation."""

import asyncio
import time
from dataclasses import dataclass, field

from . import clm
from .client import VikingError
from .protocols import strip_thinking
from .records import RecordKind as K
from .tool_protocols import hidden_chain, tool_protocol

LEASE_SECONDS = 15 * 60


def codex_replayed_output(output):
    """Project native response items to the form Codex sends with its tool result."""
    replayed = []
    for item in output:
        if item.get("type") not in {"reasoning", "function_call", "custom_tool_call"} and item.get("role") != "assistant":
            replayed.append(item)
            continue
        value = item.copy()
        value.pop("metadata", None)
        value.pop("internal_chat_message_metadata_passthrough", None)
        if value.get("type") in {"message", "reasoning", "function_call"}:
            value.pop("status", None)
        if value.get("type") == "reasoning":
            value.setdefault("content", None)
        replayed.append(value)
    return replayed


@dataclass
class Handoff:
    uri: str
    key: str
    scope: str
    session: str
    anchors: tuple[str, ...]
    upstream_id: str
    policy: dict
    window: int
    body: dict
    document: clm.ContextFile
    tail: list
    expires: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def responses_user_chain(messages):
    return hidden_chain(codex_replayed_output(messages), "responses")


class LiveContextCLI:
    def __init__(self, working_set, replay):
        self.working_set, self.replay = working_set, replay
        self.by_reply = {}

    async def open(self, request, body, tail, anchors, *, visible=None):
        if visible is not None:
            adapter = tool_protocol("responses")
            history = adapter.strip_lead(adapter.messages(request.original))
            prefix = await asyncio.to_thread(responses_user_chain, history)
            dropped, _ = adapter.split_reasoning(visible)
            anchors = tuple(dict.fromkeys(
                hidden_chain(codex_replayed_output(items), "responses", prefix)[-1]
                for items in (visible, dropped) if items
            ))
        uri = request.clm_status["uri"]
        key = request.working_context_key
        document = clm.ContextFile(body, request.protocol)
        await self.working_set.save(key, uri, document.text, open_handoff=True)
        handoff = Handoff(
            uri,
            key,
            request.scope,
            request.session,
            anchors,
            request.upstream["id"],
            request.root["policy"],
            request.context_window,
            body,
            document,
            strip_thinking([m for m in tail if m.get("type") != "reasoning"]),
            time.monotonic() + LEASE_SECONDS,
        )
        for anchor in anchors:
            self.by_reply[request.scope, request.session, anchor] = handoff

    async def consume(self, scope, session, chain, key, *, user_messages=None):
        lookup = chain
        if user_messages is not None:
            if not any(s == scope and sid == session for s, sid, _ in self.by_reply):
                return None
            lookup = await asyncio.to_thread(responses_user_chain, user_messages)
            if len(lookup) != len(chain):
                return None
        handoff = next(
            (
                (self.by_reply[scope, session, anchor], chain[i])
                for i in range(len(lookup) - 1, -1, -1)
                if (anchor := lookup[i]) and (scope, session, anchor) in self.by_reply
            ),
            None,
        )
        if handoff is None:
            return None
        handoff, matched = handoff
        if handoff.lock.locked():
            return "The context edit is already being consumed."
        async with handoff.lock:
            if not self.active(handoff):
                return None
            receipt = None
            try:
                if handoff.expires > time.monotonic():
                    edited = await self.working_set.read(key, handoff.uri)
                    candidate, receipt = clm.validate_edit(
                        handoff.document,
                        edited,
                        handoff.body,
                        handoff.policy,
                        handoff.window,
                        tail=handoff.tail,
                    )
                    if candidate is not None:
                        value = clm.snapshot([*candidate, *handoff.tail], handoff.upstream_id)
                        for anchor in ((matched,) if user_messages is not None else handoff.anchors):
                            await self.replay.put(scope, session, K.CLM_VIEW, anchor, value)
                    else:
                        receipt = None
            except (VikingError, ValueError) as error:
                if isinstance(error, VikingError) and error.reason == "openviking_http_409":
                    return "The OV working file is busy."
                receipt = (
                    "Could not read the OV working file."
                    if isinstance(error, VikingError)
                    else f"Rejected. {error}"
                )
            await self.close(handoff)
            return receipt

    def active(self, handoff):
        return any(
            self.by_reply.get((handoff.scope, handoff.session, anchor)) is handoff
            for anchor in handoff.anchors
        )

    async def close(self, handoff):
        await self.working_set.remove_handoff(handoff.key, handoff.uri)
        for anchor in handoff.anchors:
            lookup = handoff.scope, handoff.session, anchor
            if self.by_reply.get(lookup) is handoff:
                self.by_reply.pop(lookup)

    async def expire(self, *, all_handoffs=False):
        now = time.monotonic()
        pending = {item.uri: item for item in self.by_reply.values()}
        for handoff in pending.values():
            if all_handoffs or handoff.expires <= now:
                async with handoff.lock:
                    if self.active(handoff):
                        await self.close(handoff)
