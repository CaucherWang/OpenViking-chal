"""Server-side context edits: private rounds, native handoffs and durable branch replay."""

import copy
import json

import pytest
from test_app import enable_tools
from test_windows import (
    FIELDS,
    PATHS,
    client_body,
    model_reply,
    reply,
    stored,
    visible_messages,
)

from openviking_gateway import clm
from openviking_gateway.billing import reported_usage
from openviking_gateway.clm import EDIT, ContextFile
from openviking_gateway.models import Policy
from openviking_gateway.protocols import SSEDecoder
from openviking_gateway.records import RecordKind as K


def change_line(line, text):
    return {"action": "sed", "commands": [{"op": "c", "start": line, "text": text}]}


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_private_edit_and_branch_replay(running_gateway, protocol, streaming):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    field = FIELDS[protocol]
    body = client_body(protocol, streaming)
    body.pop("tools")
    body.pop("tool_choice", None)
    body[field] += [
        {"role": "assistant", "content": "OBSOLETE_RESULT " * 500},
        {"role": "assistant", "content": "SUPERSEDED_NOTE"},
        {"role": "user", "content": "Continue the current task."},
    ]
    original = copy.deepcopy(body)
    seen, outputs = [], []
    edit_next = True

    async def backend(request):
        nonlocal edit_next
        if request.path != PATHS[protocol]:
            return None
        sent = await request.json()
        seen.append(sent)
        commands = [
            {"op": "c", "match": "OBSOLETE_RESULT", "text": "COMPACT_STATE"},
            {"op": "d", "match": "SUPERSEDED_NOTE"},
        ]
        calls = [(EDIT, {"action": "sed", "commands": commands})] if edit_next else []
        edit_next = False
        result = model_reply(protocol, len(seen), calls)
        outputs.append(result)
        return await reply(request, protocol, result, streaming)

    app.state.test_backend["handler"] = backend
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "clm"}
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    visible = visible_messages(protocol, response, streaming)
    assert "answer-1" not in str(visible)  # Explanatory text of the edit round is private too.
    assert EDIT not in response.text
    assert "OBSOLETE_RESULT" not in str(seen[1][field])
    assert "SUPERSEDED_NOTE" not in str(seen[1][field])
    assert "COMPACT_STATE" in str(seen[1][field])
    assert "Continue the current task." in str(seen[1][field])
    assert await stored(app, K.CLM_VIEW)
    [record] = (await client.get("/admin/logs", headers=admin)).json()
    assert [call["kind"] for call in record["upstream_calls"]] == [
        "model",
        "tool_continuation",
    ]
    assert [call["usage"] for call in record["upstream_calls"]] == [
        reported_usage(result["usage"]) for result in outputs
    ]
    assert all(call["complete"] for call in record["upstream_calls"])
    if streaming and protocol == "responses":
        events = [SSEDecoder.data(f) for f in SSEDecoder().feed(response.content)]
        assert [e["sequence_number"] for e in events] == list(range(len(events)))

    # A fresh kernel uses durable records, not the previous loop's in-memory view.
    from openviking_gateway.kernel import MemoryKernel

    old_kernel = app.state.kernel
    app.state.kernel = MemoryKernel(old_kernel.store, old_kernel.viking)
    # Full old client history is resent; its stale results must not resurrect.
    body[field] += [*visible, {"role": "user", "content": "Next step."}]
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert "OBSOLETE_RESULT" not in str(seen[-1][field])
    assert "COMPACT_STATE" in str(seen[-1][field])
    assert "Next step." in str(seen[-1][field])

    # A descendant session inherits only records anchored in the continued reply.
    descendant_headers = {**headers, "X-OpenViking-Session": "clm-descendant"}
    response = await client.post(PATHS[protocol], headers=descendant_headers, json=body)
    assert response.status_code == 200, response.text
    assert "OBSOLETE_RESULT" not in str(seen[-1][field])
    assert "COMPACT_STATE" in str(seen[-1][field])

    # Stateful Chat Completions uses a new session for a sibling branch. The
    # other protocols still detect it by the missing reply anchor.
    original[field].append({"role": "user", "content": "A different branch."})
    branch = {**headers, "X-OpenViking-Session": "clm-sibling"} if protocol == "chat" else headers
    response = await client.post(PATHS[protocol], headers=branch, json=original)
    assert response.status_code == 200, response.text
    assert "OBSOLETE_RESULT" in str(seen[-1][field])
    assert "COMPACT_STATE" not in str(seen[-1][field])


def test_preserves_assistant_roles_and_normalizes_history_after_the_pinned_prefix():
    body = {
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "INITIAL"},
            {
                "role": "assistant",
                "content": "old",
                "tool_calls": [{"id": "c", "function": {"name": "shell", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c", "content": "verbose"},
            {"role": "user", "content": "LATEST"},
        ]
    }
    document = ContextFile(body, "chat")
    edited = document.text.replace("verbose", "summary").replace("LATEST", "current task")
    messages = document.parse(edited)
    assert messages[:2] == body["messages"][:2]
    assert messages[2]["role"] == "assistant" and "old" in messages[2]["content"]
    assert messages[3:] == [{"role": "user", "content": "summary\n\ncurrent task"}]
    assert not any(m.get("tool_calls") or m.get("role") == "tool" for m in messages)
    assert document.parse("summary without a header") == [
        *body["messages"][:2],
        {"role": "user", "content": "summary without a header"},
    ]
    assert document.parse("") == body["messages"][:2]
    assert "encrypted_content" not in clm.readable(
        {"type": "reasoning", "encrypted_content": "secret"}
    )


@pytest.mark.parametrize("change", [{"gateway_tools": False}, {"agent_windows": True}])
def test_clm_policy_excludes_conflicting_modes(change):
    with pytest.raises(ValueError):
        Policy(clm=True, **change)


async def test_gateway_can_read_then_edit_the_same_file(running_gateway):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    seen = []
    calls = [[(EDIT, {"action": "cat"})], [(EDIT, change_line(2, "summary"))], []]

    async def backend(request):
        if request.path != PATHS["chat"]:
            return None
        seen.append(await request.json())
        assert len(seen) <= len(calls)
        return await reply(
            request, "chat", model_reply("chat", len(seen), calls[len(seen) - 1]), False
        )

    app.state.test_backend["handler"] = backend
    body = client_body("chat", False)
    body.pop("tools")
    body["messages"].extend(
        [
            {"role": "assistant", "content": "obsolete private output"},
            {"role": "user", "content": "Continue the current task."},
        ]
    )
    response = await client.post(
        PATHS["chat"], headers={"Authorization": "Bearer " + key["key"]}, json=body
    )
    assert response.status_code == 200, response.text
    assert len(seen) == 3
    assert "     2  obsolete private output" in str(seen[1]["messages"])
    assert "obsolete private output" not in str(seen[2]["messages"])
    assert "summary" in str(seen[2]["messages"])
    assert "Continue the current task." in str(seen[2]["messages"])


async def test_edit_gate_noop_and_growth():
    body = {
        "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "old"}]
    }
    policy = Policy(clm=True, clm_edit_gate="shrink").model_dump()
    assert (await clm.edit(body, "chat", change_line(2, "old"), policy, 32000))[0] is None
    growth = change_line(2, "much longer " * 500)
    with pytest.raises(ValueError, match="growing"):
        await clm.edit(body, "chat", growth, policy, 32000)
    assert (await clm.edit(body, "chat", growth, {**policy, "clm_edit_gate": "fit"}, 32000))[0]


@pytest.mark.parametrize("tool_mode", [True, False])
async def test_shrink_gate_uses_normalized_before_and_after(tool_mode):
    body = {
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "tool", "tool_call_id": "metadata-" * 500, "content": "old"},
        ]
    }
    policy = Policy(clm=True, clm_edit_gate="shrink").model_dump()
    growth = "expanded result " * 80
    with pytest.raises(ValueError, match="growing"):
        if tool_mode:
            await clm.edit(body, "chat", change_line(2, growth), policy, 32000)
        else:
            document = ContextFile(body, "chat")
            clm.validate_edit(document, document.text.replace("old", growth), body, policy, 32000)


async def test_cat_grep_and_sed_use_original_file_line_numbers():
    body = {
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "remove"},
            {"role": "assistant", "content": "replace replace\nchange this line"},
            {"role": "user", "content": "latest"},
        ],
    }
    policy = Policy(clm=True).model_dump()
    candidate, listing = await clm.edit(
        body, "chat", {"action": "cat", "start": 4, "end": 5}, policy, 32000
    )
    assert candidate is None
    assert listing.splitlines() == [
        "     4  [[CTX_TURN 2 role=assistant]]",
        "     5  replace replace",
    ]
    assert (
        await clm.edit(body, "chat", {"action": "grep", "pattern": "change this"}, policy, 32000)
    ) == (None, "6:change this line")
    replacement = "summary\n[[CTX_TURN 3 role=user]]"
    commands = [
        {"op": "d", "start": 2},
        {"op": "s", "start": 5, "pattern": "replace", "text": "new", "global": True},
        {"op": "c", "start": 6, "text": replacement},
    ]
    candidate, _ = await clm.edit(
        body, "chat", {"action": "sed", "commands": commands}, policy, 32000
    )
    assert "remove" not in str(candidate) and "replace" not in str(candidate)
    assert candidate[-2] == {"role": "assistant", "content": "new new\n" + replacement}
    assert candidate[-1] == body["messages"][-1]


async def test_content_address_can_edit_latest_user_or_narrow_by_role():
    body = {
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "repeated first"},
            {"role": "assistant", "content": "repeated second"},
            {"role": "user", "content": "repeated latest"},
        ]
    }
    policy = Policy(clm=True).model_dump()
    command = {"op": "c", "match": "repeated", "text": "summary"}
    args = {"action": "sed", "commands": [command]}
    with pytest.raises(ValueError, match="Several context sections"):
        await clm.edit(body, "chat", args, policy, 32000)
    command["last"] = True
    candidate, _ = await clm.edit(body, "chat", args, policy, 32000)
    assert candidate[-1] == {"role": "user", "content": "summary"}
    command["role"] = "assistant"
    candidate, _ = await clm.edit(body, "chat", args, policy, 32000)
    assert "repeated first" in str(candidate)
    assert "repeated second" not in str(candidate)
    assert "summary" in str(candidate)
    assert candidate[-1] == body["messages"][-1]


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
async def test_edit_then_client_tool_handoff(running_gateway, protocol):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    seen = []

    async def backend(request):
        if request.path != PATHS[protocol]:
            return None
        seen.append(await request.json())
        calls = (
            [(EDIT, change_line(2, "summary"))]
            if len(seen) == 1
            else ([("shell", {"command": "test"})] if len(seen) == 2 else [])
        )
        return await reply(request, protocol, model_reply(protocol, len(seen), calls), False)

    app.state.test_backend["handler"] = backend
    body = client_body(protocol, False)
    body[FIELDS[protocol]].append({"role": "assistant", "content": "old result"})
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "handoff"}
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    [(uri, saved)] = app.state.test_backend["working_files"]["user-key"].items()
    directory, filename = uri.removeprefix("viking://~/working_set/").split("/")
    assert len(directory) == 64 and filename == "LIVE_CTX_MAIN.txt"
    assert "summary" in saved
    assert "old result" not in saved
    visible = visible_messages(protocol, response, False)
    assert "shell" in str(visible) and EDIT not in str(visible)
    identifier = "gateway-2-0"
    result = (
        {"role": "tool", "tool_call_id": identifier, "content": "passed"}
        if protocol == "chat"
        else {"type": "function_call_output", "call_id": identifier, "output": "passed"}
        if protocol == "responses"
        else {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": identifier, "content": "passed"}],
        }
    )
    body[FIELDS[protocol]] += [*visible, result]
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert "old result" not in str(seen[-1][FIELDS[protocol]])
    assert "passed" in str(seen[-1][FIELDS[protocol]])
    assert identifier in str(seen[-1][FIELDS[protocol]])


async def test_working_files_are_isolated_and_rejected_edits_preserve_original(running_gateway):
    app = running_gateway[0]
    store = app.state.kernel.working_set
    body = {
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "latest"},
        ]
    }
    await store.save("user-key", store.uri("responses", "same-session"), "other protocol")
    await store.save("user-key", store.uri("chat", "other-session"), "other session")
    await store.save(
        "user-key", store.uri("chat", "same-session", partition="key-b"), "other key partition"
    )

    async def save(text):
        await store.save("user-key", store.uri("chat", "same-session"), text)

    await save(clm.ContextFile(body, "chat").text)
    edits = {
        "action": "sed",
        "commands": [
            {"op": "d", "start": 2},
            {"op": "c", "start": 4, "text": "invalid header edit"},
        ],
    }
    with pytest.raises(ValueError, match="Address only body lines"):
        await clm.edit(body, "chat", edits, Policy(clm=True).model_dump(), 32000, save=save)
    files = app.state.test_backend["working_files"]["user-key"]
    assert set(files.values()) == {
        "other protocol",
        "other session",
        "other key partition",
        clm.ContextFile(body, "chat").text,
    }
    assert all(uri.endswith("/LIVE_CTX_MAIN.txt") for uri in files)


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_mixed_calls_keep_only_context_edit_on_gateway(running_gateway, protocol, streaming):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    seen = []

    async def backend(request):
        if request.path != PATHS[protocol]:
            return None
        seen.append(await request.json())
        calls = [
            ("shell", {"command": "first-command"}),
            (EDIT, change_line(2, "edited result")),
            ("shell", {"command": "second-command"}),
        ]
        return await reply(
            request,
            protocol,
            model_reply(protocol, len(seen), calls if len(seen) == 1 else []),
            streaming,
        )

    app.state.test_backend["handler"] = backend
    body = client_body(protocol, streaming)
    body[FIELDS[protocol]].append({"role": "assistant", "content": "old result"})
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "mixed"}
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert len(seen) == 1
    assert response.text.index("first-command") < response.text.index("second-command")
    assert EDIT not in response.text
    assert EDIT in str(seen[0]["tools"])
    assert await stored(app, K.CLM_VIEW)
    visible = visible_messages(protocol, response, streaming)
    if protocol == "chat" and streaming:
        events = [SSEDecoder.data(frame) for frame in SSEDecoder().feed(response.content)]
        visible[0]["tool_calls"] = [
            {k: v for k, v in call.items() if k != "index"}
            for event in events
            if event
            for choice in event.get("choices", [])
            for call in choice["delta"].get("tool_calls", [])
        ]
    body[FIELDS[protocol]].extend(visible)
    if protocol == "responses":
        body["input"].extend(
            {
                "type": "function_call_output",
                "call_id": f"gateway-1-{idx}",
                "output": f"result-{idx}",
            }
            for idx in (0, 2)
        )
    elif protocol == "chat":
        body["messages"].extend(
            {"role": "tool", "tool_call_id": f"gateway-1-{idx}", "content": f"result-{idx}"}
            for idx in (0, 2)
        )
    else:
        body["messages"].append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"gateway-1-{idx}",
                        "content": f"result-{idx}",
                    }
                    for idx in (0, 2)
                ],
            }
        )
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    replay = str(seen[-1][FIELDS[protocol]])
    assert "edited result" in replay and "old result" not in replay
    assert "result-0" in replay and "result-2" in replay


@pytest.mark.parametrize(
    ("protocol", "streaming", "reject"),
    [
        ("chat", False, False),
        ("responses", False, False),
        ("anthropic", False, False),
        ("responses", True, False),
        ("chat", False, True),
    ],
)
async def test_ov_cli_edits_inside_normal_shell_handoff(
    running_gateway, gateway_backend, protocol, streaming, reject
):
    import re

    import httpx

    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client,
        admin,
        clm=True,
        clm_mode="cli",
        clm_edit_gate="shrink",
        profile=False,
        soul=False,
        capture=False,
    )
    field = FIELDS[protocol]
    body = client_body(protocol, streaming)
    if protocol == "responses":
        body["tools"] = [{"type": "custom", "name": "exec"}]
    body[field] += [
        {"role": "assistant", "content": "obsolete output"},
        {"role": "user", "content": "Continue the current task."},
    ]
    original = copy.deepcopy(body)
    seen, files = [], []

    async def backend(request):
        if request.path != PATHS[protocol]:
            return None
        seen.append(await request.json())
        if len(seen) == 1:
            uri = re.search(
                r"Current OV file: (viking://[^\s\\]+/LIVE_CTX_MAIN\.txt)", str(seen[-1])
            )[1]
            files.append(uri)
            assert "--defer-processing --wait" in str(seen[-1])
            command = (
                f"ov get '{uri}' ctx && sed 's/obsolete outpu[t]/summary/' ctx > edited "
                f"&& ov write '{uri}' --from-file edited --defer-processing --wait && printf passed"
            )
            calls = [("shell", {"command": command})]
            if protocol == "responses":
                calls = [("exec", {})]
            value = model_reply(protocol, len(seen), calls)
            if protocol == "responses":
                item = value["output"][-1]
                item.pop("arguments")
                item.update(
                    type="custom_tool_call",
                    input=f"text(await tools.exec_command({{cmd: {json.dumps(command)}}}));",
                )
                if streaming:
                    item["metadata"] = {"transport": "test"}
                    item["internal_chat_message_metadata_passthrough"] = {"trace": "test"}
        else:
            value = model_reply(protocol, len(seen))
        return await reply(request, protocol, value, streaming)

    app.state.test_backend["handler"] = backend
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "cli-clm"}
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert len(seen) == 1 and EDIT not in str(seen[0]["tools"])
    assert "printf passed" in response.text
    assert not await stored(app, K.CLM_VIEW)

    directory, category, _, filename = files[0].removeprefix("viking://~/working_set/").split("/")
    assert len(directory) == 64 and category == "handoffs" and filename == "LIVE_CTX_MAIN.txt"
    async with httpx.AsyncClient(base_url=gateway_backend[0]) as ov:
        old = await ov.get(
            "/api/v1/content/download", params={"uri": files[0]}, headers={"X-API-Key": "user-key"}
        )
        assert old.status_code == 200 and "obsolete output" in old.text
        new = "extra text " * 1000 if reject else "summary"
        write = await ov.post(
            "/api/v1/content/write",
            headers={"X-API-Key": "user-key"},
            json={
                "uri": files[0],
                "content": old.text.replace("obsolete output", new),
                "wait": True,
                "defer_processing": True,
            },
        )
        assert write.status_code == 200
    assert not await stored(app, K.CLM_VIEW)

    identifier = "gateway-1-0"
    result = (
        {"role": "tool", "tool_call_id": identifier, "content": "local command passed"}
        if protocol == "chat"
        else {
            "type": "custom_tool_call_output",
            "call_id": identifier,
            "output": "local command passed",
        }
        if protocol == "responses"
        else {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": identifier,
                    "content": "local command passed",
                }
            ],
        }
    )
    visible = visible_messages(protocol, response, streaming)
    if protocol == "responses" and streaming:
        # These upstream-only fields are absent from the next native Codex request.
        for item in visible:
            item.pop("metadata", None)
            item.pop("internal_chat_message_metadata_passthrough", None)
            if item.get("type") == "reasoning":
                item.pop("status", None)
                item.setdefault("content", None)
    body[field] += [*visible, result]
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    replay = str(seen[-1][field])
    if reject:
        assert "obsolete output" in replay and "growing" in replay
        assert not await stored(app, K.CLM_VIEW)
    else:
        assert "obsolete output" not in replay and "summary" in replay
        assert await stored(app, K.CLM_VIEW)
    assert identifier in replay and "local command passed" in replay
    assert files[0] not in app.state.test_backend["working_files"]["user-key"]

    original[field].append({"role": "user", "content": "A sibling branch."})
    branch = {**headers, "X-OpenViking-Session": "cli-sibling"} if protocol == "chat" else headers
    response = await client.post(PATHS[protocol], headers=branch, json=original)
    assert response.status_code == 200, response.text
    assert "obsolete output" in str(seen[-1][field])


async def test_edit_rounds_are_bounded_even_when_noops(running_gateway):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, clm_max_rounds=1)
    rounds = []

    async def backend(request):
        if request.path != PATHS["chat"]:
            return None
        rounds.append(await request.json())
        return await reply(
            request,
            "chat",
            model_reply("chat", len(rounds), [(EDIT, {"action": "cat"})]),
            False,
        )

    app.state.test_backend["handler"] = backend
    response = await client.post(
        PATHS["chat"],
        headers={"Authorization": "Bearer " + key["key"]},
        json=client_body("chat", False),
    )
    assert response.status_code == 502
    assert "Context edit limit reached" in str(rounds[-1])
    assert len(rounds) == 3  # One edit, one refusal with a chance to continue, then stop.


def test_newer_compaction_takes_precedence_over_a_snapshot():
    from types import SimpleNamespace

    request = SimpleNamespace(
        disabled=False,
        upstream={"id": "up"},
        body_chain=["a"],
        capture_chain=["a"],
        records={
            (K.CLM_VIEW, "a"): {"upstream_id": "up", "version": "v1", "messages": []},
            (K.REPLACEMENT, "a"): {"text": "new emergency summary"},
        },
    )
    assert not clm.apply_view(request)


async def test_status_is_immutable_and_replayed(running_gateway):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    seen = []

    async def backend(request):
        if request.path != PATHS["chat"]:
            return None
        seen.append(await request.json())
        return await reply(request, "chat", model_reply("chat", len(seen)), False)

    app.state.test_backend["handler"] = backend
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "status"}
    body = client_body("chat", False)
    response = await client.post(PATHS["chat"], headers=headers, json=body)
    visible = visible_messages("chat", response, False)
    first = seen[0]["messages"][0:3]
    assert "gateway-clm" in str(first)
    assert "gateway-clm" not in response.text
    body["messages"] += [*visible, {"role": "user", "content": "Continue"}]
    response = await client.post(PATHS["chat"], headers=headers, json=body)
    assert response.status_code == 200
    assert seen[-1]["messages"][0:3] == first
    assert len(await stored(app, K.CLM_STATUS)) == 2


@pytest.mark.parametrize("protocol", ["responses", "anthropic"])
async def test_edit_does_not_reuse_reasoning_generated_on_old_prefix(running_gateway, protocol):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(client, admin, clm=True, profile=False, soul=False, capture=False)
    seen = []

    async def backend(request):
        if request.path != PATHS[protocol]:
            return None
        seen.append(await request.json())
        value = model_reply(
            protocol,
            len(seen),
            [(EDIT, change_line(2, "short summary"))] if len(seen) == 1 else [],
        )
        if len(seen) == 1:
            if protocol == "responses":
                value["output"].insert(
                    0,
                    {
                        "type": "reasoning",
                        "id": "rs_old",
                        "encrypted_content": "OLD_PREFIX_CIPHER",
                        "summary": [],
                    },
                )
            else:
                value["content"].insert(
                    0,
                    {
                        "type": "thinking",
                        "thinking": "old reasoning",
                        "signature": "OLD_PREFIX_SIGNATURE",
                    },
                )
        return await reply(request, protocol, value, False)

    app.state.test_backend["handler"] = backend
    body = client_body(protocol, False)
    body[FIELDS[protocol]].append({"role": "assistant", "content": "obsolete output"})
    response = await client.post(
        PATHS[protocol], json=body, headers={"Authorization": "Bearer " + key["key"]}
    )
    assert response.status_code == 200, response.text
    continuation = str(seen[1][FIELDS[protocol]])
    assert "OLD_PREFIX" not in continuation
    assert "Internal context editing result" in continuation
    assert "short summary" in continuation


def test_nudge_tiers_rearm_and_urgent_band_tracks_tool_output():
    tier = 0
    for used, peak, expected in [
        (24999, 0, ""),
        (25000, 0, "25"),
        (49000, 0, ""),
        (50000, 0, "50"),
        (75000, 0, "75"),
        (76000, 0, ""),
        (24000, 0, ""),
        (50500, 0, "50"),
        (85500, 0, "75"),
        (85501, 0, "urgent"),
        (86000, 0, "urgent"),
        (60000, 18000, "urgent"),
        (47500, 100000, ""),
        (47501, 100000, "urgent"),
    ]:
        tier, kind, _ = clm.nudge(used, 100000, peak, tier)
        assert kind == expected, (used, peak)


def test_peak_counts_last_three_actual_outputs_across_protocols():
    messages = [
        {"role": "tool", "content": "o" * 80000},
        {"type": "function_call_output", "output": "z" * 8000},
        {"type": "custom_tool_call_output", "output": "a" * 4000},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "content": "x" * 40},
                {"type": "text", "text": "user message " * 2000},
            ],
        },
    ]
    assert clm.recent_output_peak(messages) == 2000
    messages[-1]["content"].append({"type": "tool_result", "content": "y" * 800})
    assert clm.recent_output_peak(messages) == 1000


@pytest.mark.parametrize("mode", ["tool", "cli"])
async def test_model_receives_tier_once_then_repeated_urgent_nudges(running_gateway, mode):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client,
        admin,
        clm=True,
        clm_mode=mode,
        context_window=100000,
        compaction=False,
        capture=False,
        profile=False,
        soul=False,
    )
    seen = []
    # Return controlled upstream usage so the client steps cross the tiers without a large prompt.
    counts = [26000, 27000, 51000, 76000, 87000, 88000, 24000, 26000, 100]

    async def backend(request):
        if request.path == PATHS["chat"]:
            sent = await request.json()
            seen.append(sent["messages"][-1]["content"])
            value = model_reply("chat", len(seen))
            value["usage"]["prompt_tokens"] = counts[len(seen) - 1]
            return await reply(request, "chat", value, False)

    app.state.test_backend["handler"] = backend
    body = client_body("chat", False)
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "nudge-tiers"}
    for i in range(len(counts)):
        response = await client.post(PATHS["chat"], headers=headers, json=body)
        assert response.status_code == 200, response.text
        body["messages"] += [
            *visible_messages("chat", response, False),
            {"role": "user", "content": f"Continue step {i}."},
        ]
    assert clm.TIERS[25] in seen[1] and clm.TIERS[25] not in seen[2]
    assert clm.TIERS[50] in seen[3] and clm.TIERS[75] in seen[4]
    assert all("THIS TURN" in text for text in seen[5:7])
    assert clm.TIERS[25] in seen[8]
    if mode == "cli":
        assert all("Current OV file:" in text for text in seen)


@pytest.mark.parametrize("mode", ["tool", "cli"])
async def test_large_tool_output_advances_urgent_nudge(running_gateway, mode):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client,
        admin,
        clm=True,
        clm_mode=mode,
        context_window=100000,
        compaction=False,
        capture=False,
        profile=False,
        soul=False,
    )
    seen = []

    async def backend(request):
        if request.path == PATHS["chat"]:
            sent = await request.json()
            seen.append(sent["messages"])
            calls = [("shell", {"command": "inspect"})] if len(seen) == 1 else []
            value = model_reply("chat", len(seen), calls)
            value["usage"]["prompt_tokens"] = 55000
            return await reply(request, "chat", value, False)

    app.state.test_backend["handler"] = backend
    body = client_body("chat", False)
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "nudge-tool-output"}
    response = await client.post(PATHS["chat"], headers=headers, json=body)
    assert response.status_code == 200
    body["messages"] += [
        *visible_messages("chat", response, False),
        {"role": "tool", "tool_call_id": "gateway-1-0", "content": "检" * 10000},
    ]
    response = await client.post(PATHS["chat"], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert "Condense your context THIS TURN" in seen[1][-1]["content"]
    assert "检" * 10000 in seen[1][-1]["content"]


async def test_private_edit_round_also_receives_urgent_nudge(running_gateway):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client, admin, clm=True, context_window=100000, capture=False, profile=False, soul=False
    )
    seen = []

    async def backend(request):
        if request.path == PATHS["chat"]:
            sent = await request.json()
            seen.append(sent)
            calls = [(EDIT, {"action": "cat"})] if len(seen) == 1 else []
            value = model_reply("chat", len(seen), calls)
            value["usage"]["prompt_tokens"] = 88000
            return await reply(request, "chat", value, False)

    app.state.test_backend["handler"] = backend
    response = await client.post(
        PATHS["chat"],
        headers={"Authorization": "Bearer " + key["key"]},
        json=client_body("chat", False),
    )
    assert response.status_code == 200, response.text
    assert "Condense your context THIS TURN" in seen[1]["messages"][-1]["content"]
    assert "THIS TURN" not in response.text
