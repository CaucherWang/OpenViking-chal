# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Server-owned editable context. No model code executes in the gateway process.

A view replaces history through a client-visible reply anchor, never the client's
history itself. OpenViking working files mirror the editable text; replay records
remain the source of truth for restoring a conversation branch.
"""

import asyncio
import copy
import re
from bisect import bisect_left
from itertools import accumulate
from urllib.parse import urlencode
from weakref import WeakValueDictionary

import async_timeout
import orjson

from .blocks import block as context_block
from .blocks import token_estimate
from .client import VikingError
from .compaction import active_cut, estimate
from .protocols import is_user, text_content
from .records import RecordKind as K
from .storage import digest
from .tool_protocols import tool_protocol

SHELL_TOOLS = {"bash", "shell", "shell_command", "exec_command", "exec", "terminal", "run_command"}
EDIT = "openviking_edit_context"
LEGACY_EDIT = "openviking_context_bash"
FILE_NAME = "LIVE_CTX_MAIN.txt"
MAX_FILE_BYTES = 16 * 1024 * 1024
WORKING_FILE_WRITE_SECONDS = 60
# A separate storage operation can hold the exact path while a gateway write
# waits. Spread explicit conflict retries over time without extending the
# request's existing deadline.
WORKING_FILE_CONFLICT_DELAYS = (0.05, 0.15, 0.35, 1, 2, 4, 8, 8, None)


class WorkingSet:
    def __init__(self, viking):
        self.viking = viking
        self._writes = WeakValueDictionary()

    @staticmethod
    def uri(protocol, session, branch=None, *, partition=""):
        # OV already isolates users. A gateway partition can subdivide one OV user.
        session_id = digest("\0".join((protocol, session, partition)))
        directory = f"viking://~/working_set/{session_id}"
        if branch:
            directory += f"/handoffs/{branch}"
        return f"{directory}/{FILE_NAME}"

    async def save(self, key, uri, text):
        if len(text.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("Context file exceeds 16 MiB.")
        body = {"uri": uri, "content": text, "wait": True, "defer_processing": True}
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.viking.budget(WORKING_FILE_WRITE_SECONDS)
            lock = self._writes.setdefault((digest(key), uri), asyncio.Lock())
            async with async_timeout.timeout_at(deadline), lock:
                for delay in WORKING_FILE_CONFLICT_DELAYS:
                    try:
                        await self.viking.request(
                            "POST", "/api/v1/content/write", key, body,
                            timeout=self.viking.budget(deadline - loop.time()),
                        )
                        return
                    except VikingError as error:
                        # Only retry a rejected write. An unanswered write can
                        # still commit on the server and must not be replayed here.
                        if error.reason != "openviking_http_409" or delay is None:
                            raise
                        await asyncio.sleep(delay)
        except (asyncio.TimeoutError, VikingError) as error:
            raise ValueError("Could not save the OV working file.") from error

    async def read(self, key, uri):
        query = urlencode({"uri": uri, "raw": "true"})
        return await self.viking.request(
            "GET", f"/api/v1/content/read?{query}", key, timeout=self.viking.budget(5)
        )

    async def remove_handoff(self, key, uri):
        query = urlencode({"uri": uri})
        try:
            await self.viking.request("DELETE", f"/api/v1/fs?{query}", key, timeout=2)
        except VikingError:
            # The handoff is already closed. A failed cleanup cannot apply an old edit.
            pass


EDIT_GUIDANCE = """Keep important facts, exact identifiers, decisions, failed approaches
and remaining work. Replace stale outputs and superseded notes with specific summaries.
The original instructions and initial task are pinned.
Edits take effect on the next model call. Keep context maintenance internal."""

TOOL_PROMPT = f"""Edit your OV live context in one {EDIT} call.
Use action "sed" and batch changes. To address an entire message, give a short
literal "match" from its body. Use "role" to narrow the match or "last":true
to select the latest matching message when several match. For example:
{{"action":"sed","commands":[{{"op":"c","match":"Tests finished with","text":"Short summary."}},{{"op":"d","match":"Obsolete output"}}]}}
Use d to delete, c to change, and s to substitute literal "pattern" with "text"
once per line (or use "global":true, like s///g). For precise line edits, use
1-based "start" and optional inclusive "end". Use "cat" or literal "grep" only
when you need to inspect the file. Keep the headers of sections you retain.
{EDIT_GUIDANCE}"""

CLI_PROMPT = f"""Your OV live context is a text file named {FILE_NAME}. In your
normal shell or exec tool, use the file URI from the latest Gateway status. For example:
tmp=$(mktemp) && trap 'rm -f "$tmp" "$tmp.edited"' EXIT &&
  ov get "$URI" "$tmp" && sed 's/obsolete text/short summary/' "$tmp" > "$tmp.edited" &&
  ov write "$URI" --from-file "$tmp.edited" --defer-processing --wait
You can combine these commands with task workspace commands in the same exec.
Locate text using the [[CTX_TURN n role=...]] headers.
{EDIT_GUIDANCE}"""

HEADER = re.compile(r"^\[\[CTX_TURN[ \t]+(\d+)[ \t]+role=([A-Za-z]+)\]\][ \t]*$", re.M)


def definitions(policy):
    if not policy.get("clm") or policy.get("clm_mode", "tool") != "tool":
        return []
    line = {"type": "integer", "minimum": 1}
    text = {"type": "string"}
    return [
        {
            "type": "function",
            "function": {
                "name": EDIT,
                "description": "Read, search, or edit your OV live context with cat, grep, and sed operations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["cat", "grep", "sed"]},
                        "start": {
                            **line,
                            "description": "First line for cat or grep. Defaults to 1.",
                        },
                        "end": {**line, "description": "Last line for cat or grep, inclusive."},
                        "pattern": {**text, "description": "Literal search string for grep."},
                        "commands": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "op": {"type": "string", "enum": ["d", "c", "s"]},
                                    "start": line,
                                    "end": line,
                                    "match": {
                                        **text,
                                        "description": "Literal substring addressing a whole message.",
                                    },
                                    "role": {
                                        **text,
                                        "description": "Optional message role to narrow match.",
                                    },
                                    "last": {
                                        "type": "boolean",
                                        "description": "Select the latest message when several match.",
                                    },
                                    "text": {**text, "description": "New text for c or s."},
                                    "pattern": {
                                        **text,
                                        "description": "Literal search string for s.",
                                    },
                                    "global": {
                                        "type": "boolean",
                                        "description": "Replace all matches per line for s.",
                                    },
                                },
                                "required": ["op"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def shell_tool(tool):
    definition = tool.get("function", tool)
    if not isinstance(definition, dict):
        return False
    if tool.get("type") == "namespace":
        return any(shell_tool(t) for t in tool.get("tools", []) if isinstance(t, dict))
    name = definition.get("name")
    return isinstance(name, str) and name.rsplit(".", 1)[-1].lower() in SHELL_TOOLS


def mode(request):
    policy = request.root["policy"]
    if not policy.get("clm") or request.disabled or not request.tools_active:
        return None
    if policy.get("clm_mode", "tool") == "tool":
        return "tool" if any(t["function"]["name"] == EDIT for t in request.root["tools"]) else None
    if not request.tools_closed and any(
        shell_tool(t) for t in request.original.get("tools") or [] if isinstance(t, dict)
    ):
        return "cli"
    return None


def enabled(request):
    return mode(request) is not None


def is_context_call(call):
    return call.get("function", {}).get("name") == EDIT


TIERS = {
    25: "Record tried approaches and verified facts as you work.",
    50: "Finish the current operation, then condense settled history once.",
    75: "Compact stale history now. Keep verified facts, failed approaches and next steps.",
}


def recent_output_peak(messages):
    """Count the three newest native tool results, including parallel Anthropic results."""
    sizes = []
    for message in reversed(messages):
        if message.get("role") == "tool":
            outputs = [message.get("content", "")]
        elif message.get("type") in {"function_call_output", "custom_tool_call_output"}:
            outputs = [message.get("output", "")]
        elif message.get("role") == "user" and isinstance(message.get("content"), list):
            outputs = (
                p.get("content", "")
                for p in reversed(message["content"])
                if isinstance(p, dict) and p.get("type") == "tool_result"
            )
        else:
            continue
        for output in outputs:
            text = output if isinstance(output, str) else orjson.dumps(output).decode()
            sizes.append(token_estimate(text))
            if len(sizes) == 3:
                return max(sizes)
    return max(sizes, default=0)


def nudge(used, window, peak, previous_tier):
    """Return the rearmed highest tier and this turn's optional model instruction."""
    crossed = max((t for t in TIERS if 100 * used >= t * window), default=0)
    last_fired = min(crossed, previous_tier)
    target = input_target(window)
    band = min(target // 2, max(target // 10, 2 * peak))
    if target - used < band:
        advice = (
            "Condense your context THIS TURN before doing more task work. "
            "Preserve the current task, conclusions and next steps."
        )
        if 2 * peak > target // 10:
            advice += f" A recent tool result used ~{peak} tokens; keep the next output short."
        return last_fired, "urgent", advice
    if crossed > last_fired:
        return crossed, str(crossed), TIERS[crossed]
    return last_fired, "", ""


def previous_tier(request):
    for anchor in reversed(request.capture_chain):
        state = request.records.get((K.CLM_NUDGE_STATE, anchor))
        if state is not None:
            return state["tier"]
    return 0


async def turn_nudge(request, messages, used):
    peak = await asyncio.to_thread(recent_output_peak, messages)
    tier, kind, advice = nudge(used, request.context_window, peak, request.clm_nudge_tier)
    request.clm_nudge_tier = tier
    if kind:
        counts = request.metrics.setdefault("clm_nudges", {})
        counts[kind] = counts.get(kind, 0) + 1
    return advice


async def remind(store, request, policy, *, uri=None, edit_result=None):
    """Attach an immutable status to the current client item, preserving signatures.

    Rewriting a transient message on the next call would change the history before
    native signed/encrypted reasoning. Replay this text byte-for-byte instead.
    """
    if not enabled(request) or (mode(request) == "cli" and not uri):
        return
    if request.kind not in {"user", "continuation"}:
        return
    if not request.capture_chain:
        return
    anchor = request.capture_chain[-1]
    adapter = tool_protocol(request.protocol)
    messages = request.body[adapter.field]
    if not anchor or not messages or not adapter.accepts_context(messages[-1]):
        return
    if not uri and (existing := request.records.get((K.CLM_STATUS, anchor))):
        request.clm_nudge_tier = existing.get("tier", request.clm_nudge_tier)
        return
    used, window = request.context_tokens, request.context_window
    advice = await turn_nudge(request, messages, used)
    if not advice:
        advice = (
            "Compact stale history now."
            if used >= window * policy.clm_soft_ratio
            else "Edit stale history when useful."
        )
    text = f"~{used}/{window} context tokens. {advice}"
    if uri:
        if edit_result:
            text += f" Previous edit: {edit_result}"
        value = {
            "anchor": anchor,
            "uri": uri,
            "text": context_block("gateway-clm", text + f" Current OV file: {uri}"),
        }
        adapter.append_context(messages[-1], value["text"])
        return value
    value = await store.replay.put(
        request.scope,
        request.session,
        K.CLM_STATUS,
        anchor,
        {"text": context_block("gateway-clm", text), "tier": request.clm_nudge_tier},
    )
    request.clm_nudge_tier = value.get("tier", request.clm_nudge_tier)
    request.records[K.CLM_STATUS, anchor] = value
    adapter.append_context(messages[-1], value["text"])


def latest_view(request):
    """Only a snapshot anchored in this exact history branch may apply."""
    if request.disabled:
        return -1, None
    for index in range(len(request.body_chain) - 1, -1, -1):
        anchor = request.body_chain[index]
        value = request.records.get((K.CLM_VIEW, anchor)) or request.records.get(
            (K.CLM_BUDGET_VIEW, anchor)
        )
        if value and value.get("upstream_id") == request.upstream["id"]:
            return index, value
    return -1, None


def apply_view(request):
    index, value = latest_view(request)
    if index < 0 or index <= active_cut(request):
        return False
    field = tool_protocol(request.protocol).field
    messages = request.body[field]
    # Live instructions win over a snapshot; they never enter editable storage.
    pinned = [m for m in messages[: index + 1] if m.get("role") in {"system", "developer"}]
    prefix = [*pinned, *copy.deepcopy(value["messages"])]
    request.body[field] = [*prefix, *messages[index + 1 :]]
    request.body_chain = [""] * len(prefix) + request.body_chain[index + 1 :]
    request.metrics["clm_view_applied"] = value["version"]
    return True


def snapshot(messages, upstream_id):
    from .storage import digest

    messages = [m for m in messages if m.get("role") not in {"system", "developer"}]
    return {
        "messages": messages,
        "upstream_id": upstream_id,
        "version": digest(orjson.dumps(messages).decode()),
    }


def readable(message):
    """Do not serialize opaque reasoning, signatures, provider metadata or image blobs."""
    if message.get("type") == "reasoning":
        return "[Prior reasoning omitted from editable transcript.]"
    parts = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        parts.append(reasoning)
    text = text_content(message)
    if text:
        parts.append(text)
    for call in message.get("tool_calls") or []:
        parts.append(orjson.dumps(call.get("function", {})).decode())
    kind = message.get("type", "")
    if kind in {"function_call", "custom_tool_call"}:
        parts.append(
            orjson.dumps(
                {k: message[k] for k in ("name", "arguments", "input") if k in message}
            ).decode()
        )
    elif kind in {"function_call_output", "custom_tool_call_output"}:
        output = message.get("output", "")
        parts.append(output if isinstance(output, str) else orjson.dumps(output).decode())
    # Anthropic tool blocks are part of content, not top-level calls.
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if part.get("type") in {"tool_use", "tool_result"}:
                parts.append(orjson.dumps(part).decode())
    return "\n".join(p for p in parts if p)


def has_media(value):
    if isinstance(value, dict):
        if isinstance(value.get("type"), str) and value["type"] in {
            "image",
            "image_url",
            "input_image",
            "input_file",
            "document",
            "input_audio",
            "audio",
            "video",
        }:
            return True
        return any(has_media(v) for v in value.values())
    return isinstance(value, list) and any(has_media(v) for v in value)


class ContextFile:
    def __init__(self, body, protocol):
        self.protocol = protocol
        messages = tool_protocol(protocol).messages(body)
        first = next((i for i, m in enumerate(messages) if is_user(m)), -1)
        self.prefix = [
            copy.deepcopy(m)
            for i, m in enumerate(messages)
            if m.get("role") in {"system", "developer"} or i == first
        ]
        self.editable = [
            m
            for i, m in enumerate(messages)
            if m.get("role") not in {"system", "developer"} and i != first
        ]
        self.blocks = []
        for i, message in enumerate(self.editable, start=1):
            role = message.get("role") or (
                "tool" if message.get("type", "").endswith("output") else "assistant"
            )
            self.blocks.append(f"[[CTX_TURN {i} role={role}]]\n{readable(message)}")
        self.text = "\n\n".join(self.blocks)

    def replay(self, sections):
        history = []
        for role, body in sections:
            text = body.strip()
            if not text:
                continue
            role = "assistant" if role.lower() == "assistant" else "user"
            if history and history[-1]["role"] == role:
                history[-1]["content"] += "\n\n" + text
            else:
                history.append({"role": role, "content": text})
        return tool_protocol(self.protocol).join_replayed_history([*self.prefix, *history])

    def replay_blocks(self, blocks):
        sections = []
        for block in blocks:
            if block:
                header, _, text = block.partition("\n")
                sections.append((HEADER.fullmatch(header)[2], text))
        return self.replay(sections)

    def parse(self, edited):
        matches = list(HEADER.finditer(edited))
        first = matches[0].start() if matches else len(edited)
        sections = [("user", edited[:first])]
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(edited)
            sections.append((match[2], edited[match.end() : end]))
        return self.replay(sections)


def line_range(args):
    start = args.get("start", 1)
    end = args.get("end", start)
    if type(start) is not int or type(end) is not int or not 1 <= start <= end:
        raise ValueError("Use positive line numbers with start at or before end.")
    return start, end


def read_lines(document, args):
    lines = document.text.split("\n") if document.blocks else []
    start, end = line_range(args)
    if "end" not in args:
        end = len(lines)
    pattern = args.get("pattern", "")
    if args["action"] == "grep" and (not isinstance(pattern, str) or not pattern):
        raise ValueError("grep requires a non-empty literal pattern.")
    output = []
    for number in range(start, min(end, len(lines)) + 1):
        line = lines[number - 1]
        match = line.find(pattern)
        if match < 0:
            continue
        if len(output) == 40:
            output.append(f"[Continue at line {number}.]")
            break
        offset = max(0, match - 60)
        preview = ("…" if offset else "") + line[offset : offset + 240]
        if len(line) > offset + 240:
            preview += "…"
        output.append(f"{number}:{preview}" if pattern else f"{number:>6}  {preview}")
    return "\n".join(output) or ("No matches." if pattern else "No lines in range.")


def sed_address(document, blocks, ends, command):
    if "match" not in command:
        if "start" not in command or command.keys() & {"role", "last"}:
            raise ValueError("Use start with an optional end, or a literal match.")
        start, end = line_range(command)
        index = bisect_left(ends, start)
        header = ends[index - 1] + 2 if index else 1
        if index >= len(blocks) or start <= header or end > ends[index]:
            raise ValueError("Address only body lines within one context section per command.")
        return index, start - header, end - header + 1

    match = command["match"]
    role, last = command.get("role"), command.get("last", False)
    if (
        command.keys() & {"start", "end"}
        or not isinstance(match, str)
        or not match.strip()
        or (role is not None and not isinstance(role, str))
        or type(last) is not bool
    ):
        raise ValueError("Use a non-empty literal match with optional role and last.")
    matches = []
    for i, block in enumerate(document.blocks):
        header, _, body = block.partition("\n")
        if match in body and (role is None or HEADER.fullmatch(header)[2] == role):
            matches.append(i)
    if not matches:
        raise ValueError("No context section matches. Use a short literal excerpt from the body.")
    if len(matches) > 1 and not last:
        raise ValueError("Several context sections match. Refine match or role, or use last.")
    index = matches[-1]
    return index, 1, len(blocks[index])


def sed_blocks(document, commands):
    if not isinstance(commands, list) or not commands:
        raise ValueError("Supply at least one sed command.")
    blocks = [block.split("\n") for block in document.blocks]
    # Each block is followed by one blank separator line in the file.
    ends = [end - 1 for end in accumulate(len(block) + 1 for block in blocks)]
    changes = []
    remaining = MAX_FILE_BYTES
    for command in commands:
        if not isinstance(command, dict):
            raise ValueError("Supply an operation and an address for each sed command.")
        op = command.get("op")
        fields = command.keys() - {"op", "start", "end", "match", "role", "last"}
        if (
            (op == "d" and fields)
            or (op == "c" and fields != {"text"})
            or (
                op == "s"
                and (not {"text", "pattern"} <= fields or fields - {"text", "pattern", "global"})
            )
            or op not in ("d", "c", "s")
        ):
            raise ValueError("Use d to delete, c with text, or s with pattern and text.")
        index, start, end = sed_address(document, blocks, ends, command)
        text = command.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Replacement text must be a string.")
        replacement = [text] if op == "c" else []
        if op == "c":
            remaining -= len(text.encode("utf-8"))
        if op == "s":
            pattern, replace_all = command["pattern"], command.get("global", False)
            if not isinstance(pattern, str) or not pattern or type(replace_all) is not bool:
                raise ValueError(
                    "s requires a non-empty literal pattern and an optional boolean global."
                )
            growth = len(text.encode("utf-8")) - len(pattern.encode("utf-8"))
            for line in blocks[index][start:end]:
                count = line.count(pattern) if replace_all else int(pattern in line)
                remaining -= len(line.encode("utf-8")) + count * growth
                if remaining < 0:
                    raise ValueError("Context file exceeds 16 MiB.")
                replacement.append(line.replace(pattern, text, -1 if replace_all else 1))
        if remaining < 0:
            raise ValueError("Context file exceeds 16 MiB.")
        changes.append((index, start, end, replacement))
    previous = None
    for index, start, end, replacement in sorted(
        changes, key=lambda change: change[:3], reverse=True
    ):
        if previous and previous[0] == index and end > previous[1]:
            raise ValueError("Supply non-overlapping line ranges in a sed batch.")
        blocks[index][start:end] = replacement
        previous = index, start
    return ["\n".join(block) if len(block) > 1 else "" for block in blocks]


async def edit(body, protocol, arguments, policy, window, save=None):
    if not isinstance(arguments, dict):
        raise ValueError("Supply an action and its arguments.")
    document = ContextFile(body, protocol)
    action = arguments.get("action")
    if (action == "cat" and arguments.keys() <= {"action", "start", "end"}) or (
        action == "grep" and arguments.keys() <= {"action", "start", "end", "pattern"}
    ):
        return None, read_lines(document, arguments)
    if action != "sed" or arguments.keys() != {"action", "commands"}:
        raise ValueError("Use cat, grep, or sed with its documented arguments.")
    blocks = sed_blocks(document, arguments["commands"])
    edited = "\n\n".join(block for block in blocks if block)
    candidate, receipt = validate_edit(document, edited, body, policy, window, blocks=blocks)
    if candidate is not None and save is not None:
        await save(edited)
    return candidate, receipt


def input_target(window):
    """Reserve at least 5%, retaining the existing headroom for small windows."""
    return min(window * 95 // 100, window - min(2048, window // 4))


def validate_edit(document, edited, body, policy, window, *, tail=(), blocks=None):
    if len(edited.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("Context file exceeds 16 MiB.")
    if edited.strip() == document.text.strip():
        return None, "Context unchanged."
    if any(has_media(m) for m in document.editable):
        raise ValueError("This editable history contains media; retain it without editing.")
    if blocks is None:
        baseline = document.parse(document.text)
        candidate = document.parse(edited)
    else:
        baseline = document.replay_blocks(document.blocks)
        candidate = document.replay_blocks(blocks)
    field = tool_protocol(document.protocol).field
    # Count both sides after the same round trip, so protocol metadata cannot mask growth.
    before = estimate({**body, field: [*baseline, *tail]})
    after = estimate({**body, field: [*candidate, *tail]})
    # Keep output headroom for the next model response and the edit receipt.
    reserve = max(
        2048,
        body.get("max_output_tokens")
        or body.get("max_completion_tokens")
        or body.get("max_tokens")
        or 4096,
    )
    limit = max(0, min(input_target(window), window - reserve))
    if after > before and (policy.get("clm_edit_gate") == "shrink" or after > limit):
        raise ValueError("Edit rejected: growing context must fit the budget (or use shrink gate).")
    return candidate, f"Context edit applied: ~{before} -> ~{after} tokens."
