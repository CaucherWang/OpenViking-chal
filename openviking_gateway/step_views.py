# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Durable Chat Completions history for explicitly identified conversations."""

import asyncio
import hashlib
import time
from dataclasses import dataclass

import orjson

from .capture_store import Document
from .observe import GatewayError
from .state_store import StateStore, get_state
from .tool_protocols.chat import ChatProtocol


def fingerprint(messages):
    return hashlib.sha256(orjson.dumps(messages, option=orjson.OPT_SORT_KEYS)).hexdigest()


def assistant_key(message):
    """Match the reply the client echoes, without vendor-only metadata or notices."""
    return ChatProtocol.history_chain(ChatProtocol.omit_hidden_history([message]))[0]


def results_key(message):
    if message.get("role") == "tool":
        identifier = message.get("tool_call_id")
        return ("tool", identifier) if isinstance(identifier, str) and identifier else None
    if message.get("role") == "function":
        name = message.get("name")
        return ("function", name) if isinstance(name, str) and name else None
    return None


def pending_calls(history, reply):
    keys = {
        ("tool", call["id"])
        for call in reply.get("tool_calls") or []
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    call = reply.get("function_call")
    if isinstance(call, dict) and isinstance(call.get("name"), str):
        keys.add(("function", call["name"]))
    # During a retry or a partial handoff, some results may already be tracked.
    for message in reversed(history):
        if message is reply:
            break
        keys.discard(results_key(message))
    return keys


def incoming_delta(history, incoming):
    """Use a reply boundary when echoed, or accept only the identifiable new tail.

    Assistant messages always come from the gateway's saved history. The only
    tool results eligible for addition are those the latest reply asked for.
    """
    reply = next((m for m in reversed(history) if m.get("role") == "assistant"), {})
    pending = pending_calls(history, reply)
    boundary = matched = None
    mark = assistant_key(reply) if reply else ""
    users = []
    for index in range(len(incoming) - 1, -1, -1):
        message = incoming[index]
        role = message.get("role")
        if role == "assistant":
            if boundary is None:
                boundary = index
            if mark and assistant_key(message) == mark:
                matched = index
                break
        elif role == "user":
            users.append(index)
    # An unfamiliar assistant is still the end of the client's historical
    # prefix (for example when it rewrote or folded older context).
    if matched is not None:
        users = [index for index in reversed(users) if index > matched]
    else:
        # No matching reply delimits the rewritten prefix. Keep the newest
        # trailing user message, not an older user-role summary.
        users = [i for i in users[:1] if boundary is None or i > boundary]
    # Any user-role text before the newest pending result belongs to the old
    # context (it can be the client's summary of the turn). A follow-up, if
    # present, must come after all results from the latest assistant message.
    last_result = max(
        (i for i, message in enumerate(incoming) if results_key(message) in pending),
        default=-1,
    )
    wanted = {i for i in users if i > last_result}
    result_positions = {}
    after_reply = matched if matched is not None else boundary
    for index in range(len(incoming) - 1, after_reply if after_reply is not None else -1, -1):
        key = results_key(incoming[index])
        if key in pending:
            result_positions.setdefault(key, index)
    if pending - result_positions.keys():
        raise GatewayError(
            "session_step_conflict", "The latest reply still needs its tool call results."
        )
    selected = sorted(wanted | set(result_positions.values()))
    return [incoming[index] for index in selected]


@dataclass
class StepViews:
    store: StateStore
    scope: str
    key: str
    loaded: Document
    current: dict
    input_hash: str
    active: bool = False

    @classmethod
    async def read(cls, store, scope, session, body, incoming):
        key = "step-views:" + session
        previous = await get_state(store, scope, key)
        return cls(
            store,
            scope,
            key,
            previous,
            previous.value.get("current", {}),
            await asyncio.to_thread(fingerprint, {**body, "messages": incoming}),
        )

    @property
    def retry(self):
        return self.current.get("input_hash") == self.input_hash

    @property
    def stale(self):
        return self.input_hash in self.current.get("previous_inputs", ())

    async def write(self, value):
        if not await self.store.swap(self.scope, self.key, self.loaded, value):
            raise GatewayError("session_step_conflict", "The conversation advanced concurrently.")
        self.loaded = Document(value, self.loaded.version + 1)

    async def begin(self, request, seconds):
        old = self.loaded.value.get("pending", {})
        if old.get("expires", 0) > time.time():
            raise GatewayError(
                "session_step_conflict", "This conversation already has a step in progress."
            )
        pending = {
            "expires": time.time() + seconds,
            "user_view": request.messages,
            "model_view": request.body["messages"],
        }
        await self.write({"current": self.current, "pending": pending})
        self.active = True

    async def advance(self, messages, seconds):
        if self.active:
            pending = {
                **self.loaded.value["pending"],
                "model_view": list(messages),
                "expires": time.time() + seconds,
            }
            await self.write({"current": self.current, "pending": pending})

    async def complete(self, request, output, model, chain, body_chain, view, cut, reply):
        if not self.active:
            return
        value = {
            "user_view": [*request.messages, *output],
            "model_view": model,
            "chain": chain,
            "capture_chain": body_chain,
            "upstream": request.upstream["id"],
            "view": view,
            "cut": cut,
            "input_hash": self.input_hash,
            "reply": reply,
            "previous_inputs": [
                *self.current.get("previous_inputs", ())[-31:],
                *([self.current["input_hash"]] if self.current else []),
            ],
        }
        await self.write({"current": value})
        self.active = False

    async def abort(self):
        if self.active:
            # Never roll back a newer request which acquired an expired reservation.
            await self.store.swap(self.scope, self.key, self.loaded, {"current": self.current})
            self.active = False
