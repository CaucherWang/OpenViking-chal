# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Budget the final wire body, including native tools, before each CLM model call."""

import asyncio
import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import distribution

import orjson
import tiktoken

from . import clm
from .clm import input_target
from .observe import degrade
from .tool_protocols import tool_protocol
from .tool_protocols.common import ToolLoopError

EXHAUSTED = "context_budget_exhausted"
OMITTED = "\n[Middle of tool output omitted to fit the context window.]\n"


def exhausted(detail):
    return ToolLoopError("Context budget exhausted. " + detail, 400, code=EXHAUSTED)


@lru_cache(maxsize=1)
def budget_encoding():
    # LiteLLM ships the native CLM reference vocabulary in tiktoken's cache format.
    # Using its data path avoids importing LiteLLM's model clients to count a prompt.
    if "TIKTOKEN_CACHE_DIR" not in os.environ and "DATA_GYM_CACHE_DIR" not in os.environ:
        bundled = distribution("litellm").locate_file("litellm/litellm_core_utils/tokenizers")
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(bundled))
    return tiktoken.get_encoding("o200k_base")


def wire_tokens(raw):
    text = raw.decode("utf-8")
    encode = budget_encoding().encode_ordinary
    # Bound the cost of BPE on long uninterrupted strings such as generated tool output.
    return sum(len(encode(text[i : i + 8192])) for i in range(0, len(text), 8192))


class InputSize:
    """Use provider usage for an identical prefix and tokenize the remaining wire input."""

    def __init__(self, body, field, upstream_id, previous):
        settings = {k: v for k, v in body.items() if k != field}
        # Retain the fingerprint format so in-flight sessions can reuse their measured prefix.
        self.header = orjson.dumps([upstream_id, settings, field])
        self.envelope = orjson.dumps({**settings, field: []})
        self.previous = previous
        # A single fit can try several clipped or rolled-back versions of the same history.
        self.count = lru_cache(maxsize=128)(wire_tokens)

    def measure(self, messages):
        prefix = hashlib.sha256(self.header)
        pending = []
        measured = None
        for i, message in enumerate(messages, 1):
            raw = orjson.dumps(message)
            prefix.update(raw)
            prefix.update(b"\n")
            pending.append(raw)
            if i == self.previous.get("length") and prefix.hexdigest() == self.previous.get("hash"):
                measured = self.previous["input_tokens"]
                pending.clear()
        base = self.count(self.envelope) if measured is None else measured
        tokens = base + sum(self.count(raw) + 1 for raw in pending)
        return tokens, {"hash": prefix.hexdigest(), "length": len(messages)}


def result_item(message):
    content = message.get("content")
    return (
        message.get("role") == "tool"
        or message.get("type") in {"function_call_output", "custom_tool_call_output"}
        or (isinstance(content, list) and any(p.get("type") == "tool_result" for p in content))
    )


def shorten(content, keep):
    if isinstance(content, str) and len(content) > keep + len(OMITTED):
        half = keep // 2
        return content[: keep - half] + OMITTED + (content[-half:] if half else "")
    if isinstance(content, list):
        parts = []
        for part in content:
            if part.get("type") == "tool_result":
                part = {**part, "content": shorten(part.get("content", ""), keep)}
            elif part.get("type") in {"text", "input_text", "output_text"}:
                part = {**part, "text": shorten(part.get("text", ""), keep)}
            parts.append(part)
        return parts
    return content


def clipped(message, keep, status):
    key = "output" if "output" in message else "content"
    content = message.get(key)
    if message.get("role") == "user" and isinstance(content, list):
        # A Messages tool result can share a user turn with instructions.
        content = [
            {**part, "content": shorten(part.get("content", ""), keep)}
            if part.get("type") == "tool_result"
            else part
            for part in content
        ]
    elif isinstance(content, str) and status and content.endswith("\n\n" + status):
        # The gateway appends its budget/URI notice after the shell exit status.
        output = content.removesuffix("\n\n" + status)
        content = shorten(output, keep) + "\n\n" + status
    else:
        content = shorten(content, keep)
    return {**message, key: content}


def groups(messages):
    """Consecutive native calls/reasoning and their parallel results roll back together."""
    spans = []
    for i, msg in enumerate(messages):
        role = msg.get("role")
        result = result_item(msg)
        if not i or (
            not result
            and (
                role in {"user", "system", "developer"}
                or result_item(messages[i - 1])
                or messages[i - 1].get("role") in {"user", "system", "developer"}
                or (role == "assistant" and messages[i - 1].get("role") == "assistant")
            )
        ):
            spans.append([])
        spans[-1].append(i)
    return spans


def protected(msg, status):
    if msg.get("role") in {"system", "developer"}:
        return True
    if msg.get("role") != "user":
        return False
    if not result_item(msg):
        return True
    return any(
        p.get("type") != "tool_result" and not (p.get("type") == "text" and p.get("text") == status)
        for p in msg["content"]
    )


def commands(messages):
    descriptions = []
    for msg in messages:
        calls = [c.get("function", {}) for c in msg.get("tool_calls", [])]
        if msg.get("type") in {"function_call", "custom_tool_call"}:
            calls.append(msg)
        if isinstance(msg.get("content"), list):
            calls.extend(p for p in msg["content"] if p.get("type") == "tool_use")
        for call in calls:
            args = call.get("arguments", call.get("input", ""))
            text = args if isinstance(args, str) else orjson.dumps(args).decode()
            descriptions.append(f"{call.get('name', 'tool')} {text[:128]}")
    return descriptions[-3:]


@dataclass
class Decision:
    messages: list
    tokens: int
    stamp: dict
    changed: bool = False
    rolled_back: int = 0


def fit(request, body, window, previous):
    adapter = tool_protocol(request.protocol)
    messages = adapter.messages(body)
    # Small configured windows still leave usable space.
    target = input_target(window)
    counter = InputSize(body, adapter.field, request.upstream["id"], previous)

    def decision(items, *, changed=False, dropped=0):
        tokens, stamp = counter.measure(items)
        return Decision(items, tokens, stamp, changed, dropped)

    if any(clm.has_media(m.get("content")) or clm.has_media(m.get("output")) for m in messages):
        raise exhausted("The model input size of attached media is unavailable.")
    original = decision(messages)
    if original.tokens <= target:
        return original
    mode = clm.mode(request)
    if not mode or request.tools_closed:
        raise exhausted("The complete request exceeds the limit and editing is unavailable.")
    if request.clm_rollbacks >= request.root["policy"].get("clm_max_rounds", 4):
        raise exhausted("The model used all recovery attempts without a successful context edit.")
    uri = (request.clm_status or {}).get("uri")
    if mode == "cli" and not uri:
        raise exhausted("The current shell has no editable OV file.")
    instruction = f"Use the shell to edit {uri}." if mode == "cli" else f"Use {clm.EDIT}."
    notice = "Context limit reached. Condense stale history this turn. " + instruction
    # Leave room for the edit call and receipt. Do not fill the recovery turn to the wall.
    recovery_target = target - min(2048, target // 8)
    end = len(messages)
    start = end
    while start and result_item(messages[start - 1]):
        start -= 1
    # Bound the newest result(s) first. Preserve native IDs, output ends and exit status.
    # A bounded search handles Unicode and multipart outputs without assuming four chars/token.
    status = (request.clm_status or {}).get("text")
    if start < end:

        def cap(keep):
            items = [*messages[:start], *(clipped(m, keep, status) for m in messages[start:])]
            return decision([*items, {"role": "user", "content": notice}], changed=True)

        smallest = cap(128)
        if smallest.tokens <= recovery_target:
            lo, hi = 128, target
            best = smallest
            while lo < hi:
                mid = (lo + hi + 1) // 2
                probe = cap(mid)
                if probe.tokens <= recovery_target:
                    best, lo = probe, mid
                else:
                    hi = mid - 1
            return best
    spans = [
        span for span in groups(messages) if not any(protected(messages[i], status) for i in span)
    ]

    def rollback(n):
        removed = {i for span in spans[-n:] for i in span}
        items = [m for i, m in enumerate(messages) if i not in removed]
        tried = commands(messages[i] for i in sorted(removed))
        text = f"{notice} Rolled back {len(removed)} history items."
        if tried:
            text += " Already executed: " + " | ".join(tried)
        return decision(
            [*items, {"role": "user", "content": text}], changed=True, dropped=len(removed)
        )

    if spans:
        lo, hi = 1, len(spans)
        while lo < hi:
            mid = (lo + hi) // 2
            if rollback(mid).tokens <= recovery_target:
                hi = mid
            else:
                lo = mid + 1
        best = rollback(lo)
        if best.tokens <= target:
            return best
    if start < end and smallest.tokens <= target:
        return smallest
    raise exhausted("Protected instructions, task, tools and the edit prompt do not fit.")


async def enforce(request, body, *, initial=False):
    result = await asyncio.to_thread(
        fit, request, body, request.context_window, request.clm_measurement
    )
    request.metrics["clm_budget_input"] = result.tokens
    request.clm_sent_prefix = result.stamp
    field = tool_protocol(request.protocol).field
    updated = {**body, field: result.messages} if result.changed else body
    if request.save_working_context and (initial or result.changed):
        try:
            document = await asyncio.to_thread(clm.ContextFile, updated, request.protocol)
            await request.save_working_context(document.text)
        except ValueError as error:
            if result.changed:
                raise ToolLoopError(
                    "Cannot synchronize the reduced OV context.", 503, code="store_unavailable"
                ) from error
            degrade(request.metrics, "working_set_write_failed", primary=False)
    if result.changed:
        body[field] = result.messages
        request.clm_budget_changed = True
        request.clm_rollbacks += 1
        request.metrics["clm_budget_retries"] = request.clm_rollbacks
        if result.rolled_back:
            request.metrics["clm_budget_rolled_back"] = result.rolled_back
        else:
            request.metrics["clm_budget_clipped"] = True
    return result.changed
