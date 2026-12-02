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

LEASE_SECONDS = 15 * 60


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


class LiveContextCLI:
    def __init__(self, working_set, replay):
        self.working_set, self.replay = working_set, replay
        self.by_reply = {}

    async def open(self, request, body, tail, anchors):
        uri = request.clm_status["uri"]
        key = request.working_context_key
        document = clm.ContextFile(body, request.protocol)
        await self.working_set.save(key, uri, document.text)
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

    async def consume(self, scope, session, chain, key):
        handoff = next(
            (
                self.by_reply[scope, session, anchor]
                for anchor in reversed(chain)
                if (scope, session, anchor) in self.by_reply
            ),
            None,
        )
        if handoff is None:
            return None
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
                        for anchor in handoff.anchors:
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
        for anchor in handoff.anchors:
            lookup = handoff.scope, handoff.session, anchor
            if self.by_reply.get(lookup) is handoff:
                self.by_reply.pop(lookup)
        await self.working_set.remove_handoff(handoff.key, handoff.uri)

    async def expire(self, *, all_handoffs=False):
        now = time.monotonic()
        pending = {item.uri: item for item in self.by_reply.values()}
        for handoff in pending.values():
            if all_handoffs or handoff.expires <= now:
                async with handoff.lock:
                    if self.active(handoff):
                        await self.close(handoff)
