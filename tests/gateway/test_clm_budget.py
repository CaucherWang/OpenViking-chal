"""Pre-send CLM window checks on the actual model and tool-continuation routes."""

from types import SimpleNamespace

import orjson
import pytest
from test_app import enable_tools
from test_windows import FIELDS, PATHS, client_body, model_reply, reply, stored, visible_messages

from openviking_gateway import clm, clm_budget
from openviking_gateway.records import RecordKind as K


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize("mode", ["tool", "cli"])
async def test_budget_rollback_replay_and_protected_overflow(running_gateway, protocol, mode):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client,
        admin,
        clm=True,
        clm_mode=mode,
        context_window=24000,
        compaction=False,
        capture=False,
        profile=False,
        soul=False,
    )
    seen = []

    async def backend(request):
        if request.path == PATHS[protocol]:
            seen.append(await request.json())
            calls = (
                [("shell", {"command": "edit the working file"})]
                if mode == "cli" and len(seen) == 1
                else []
            )
            return await reply(request, protocol, model_reply(protocol, len(seen), calls), False)

    app.state.test_backend["handler"] = backend
    body = client_body(protocol, False)
    field = FIELDS[protocol]
    body[field] += [
        {"role": "assistant", "content": "retained progress"},
        {"role": "assistant", "content": "rollback-marker " * 15000},
        {"role": "user", "content": "continue the same task"},
    ]
    headers = {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": "budget-replay"}
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert "retained progress" in str(seen[0])
    assert "rollback-marker" not in str(seen[0])
    assert "Condense stale history" in str(seen[0])
    assert "continue the same task" in str(seen[0])
    assert len(clm_budget.budget_encoding().encode_ordinary(orjson.dumps(seen[0]).decode())) < 24000
    files = app.state.test_backend["working_files"]["user-key"]
    assert all("rollback-marker" not in content for content in files.values())
    assert any("retained progress" in content for content in files.values())
    assert await stored(app, K.CLM_BUDGET_VIEW)
    body[field] += visible_messages(protocol, response, False)
    if mode == "cli":
        (uri,) = [k for k in files if "/handoffs/" in k]
        files[uri] = files[uri].replace("retained progress", "saved work")
        body[field].append(
            {
                "chat": {"role": "tool", "tool_call_id": "gateway-1-0", "content": "carry on"},
                "responses": {
                    "type": "function_call_output",
                    "call_id": "gateway-1-0",
                    "output": "carry on",
                },
                "anthropic": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "gateway-1-0", "content": "carry on"}
                    ],
                },
            }[protocol]
        )
    else:
        body[field].append({"role": "user", "content": "carry on"})
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert "rollback-marker" not in str(seen[1])
    assert "carry on" in str(seen[1])
    if mode == "cli":
        assert "saved work" in str(seen[1]) and "retained progress" not in str(seen[1])
    body = client_body(protocol, False)
    body[field].append({"role": "user", "content": "pinned requirement " * 15000})
    headers["X-OpenViking-Session"] = "pinned-overflow"
    response = await client.post(PATHS[protocol], headers=headers, json=body)
    assert response.status_code == 400, response.text
    assert response.json()["reason"] == "context_budget_exhausted"
    assert response.json()["error"]["code"] == "context_length_exceeded"
    assert response.headers["X-OpenViking-Upstream-Attempted"] == "0"
    assert len(seen) == 2


def owner(protocol):
    body = client_body(protocol, False)
    return SimpleNamespace(
        protocol=protocol,
        upstream={"id": "u"},
        original=body,
        root={"tools": [{"function": {"name": clm.EDIT}}], "policy": {"clm": True}},
        tools_active=True,
        tools_closed=False,
        disabled=False,
        clm_status=None,
        clm_rollbacks=0,
    )


@pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
def test_clip_tool_output_before_rollback(protocol):
    req = owner(protocol)
    output = "BEGIN\n" + "Unicode 工具输出 " * 40000 + "\nexit_code=17"
    tool_result = {
        "chat": {"role": "tool", "tool_call_id": "r", "content": output},
        "responses": {"type": "function_call_output", "call_id": "r", "output": output},
        "anthropic": {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "r", "content": output},
                {"type": "text", "text": "Preserve my instruction."},
            ],
        },
    }[protocol]
    field = FIELDS[protocol]
    body = {**req.original, field: [*req.original[field], tool_result]}
    res = clm_budget.fit(req, body, 100000, {})
    assert res.changed and not res.rolled_back and res.tokens <= 95_000
    assert all(
        s in str(res.messages) for s in ("BEGIN", "exit_code=17", "Middle of tool output omitted")
    )
    if protocol == "anthropic":
        assert "Preserve my instruction." in str(res.messages)
    assert output in str(body).replace("\\n", "\n")
    req.clm_rollbacks = 4
    with pytest.raises(clm_budget.ToolLoopError, match="all recovery attempts"):
        clm_budget.fit(req, body, 100000, {})


@pytest.mark.parametrize(
    ("window", "target"), [(100_000, 95_000), (200_000, 190_000), (8_192, 6_144)]
)
def test_input_target_reserves_at_least_five_percent(window, target):
    assert clm_budget.input_target(window) == target


def test_measurement_reuses_only_the_actual_identical_prefix():
    body = {
        "model": "m",
        "tools": [{"description": "a schema"}],
        "messages": [{"role": "user", "content": "x" * 4000}],
    }
    first = clm_budget.InputSize(body, "messages", "u", {})
    units, stamp = first.measure(body["messages"])
    actual = {**stamp, "input_tokens": 800}
    items = [*body["messages"], {"role": "assistant", "content": "continue"}]
    reused = clm_budget.InputSize(body, "messages", "u", actual).measure(items)[0]
    assert 800 < reused < 900
    assert clm_budget.InputSize(body, "messages", "other", actual).measure(items)[0] > units
    changed = {**body, "tools": []}
    assert clm_budget.InputSize(changed, "messages", "u", actual).measure(items) == (
        clm_budget.InputSize(changed, "messages", "u", {}).measure(items)
    )


def test_budget_counts_unmeasured_wire_text_and_tools_in_tokens():
    req = owner("responses")
    text = "function read_file(path) { return files[path]; }\n" * 2200
    body = {**req.original, "input": [{"role": "user", "content": text}]}
    assert len(orjson.dumps(body)) > 100_000
    result = clm_budget.fit(req, body, 100000, {})
    reference = len(clm_budget.budget_encoding().encode_ordinary(orjson.dumps(body).decode()))
    assert abs(result.tokens - reference) < 32 and not result.changed
    body["tools"] = [{"type": "function", "name": "read_file", "description": "0 ? " * 55000}]
    with pytest.raises(clm_budget.ToolLoopError, match="do not fit"):
        clm_budget.fit(req, body, 100000, {})


@pytest.mark.parametrize("streaming", [False, True])
async def test_private_read_continuation_must_fit_and_can_then_edit(running_gateway, streaming):
    app, client, admin, key, _, _ = running_gateway
    await enable_tools(
        client,
        admin,
        clm=True,
        context_window=100000,
        compaction=False,
        capture=False,
        profile=False,
        soul=False,
    )
    seen = []
    body = client_body("chat", streaming)
    body["messages"] += [
        {"role": "assistant", "content": "old-marker\n" + ("7?" * 115 + "\n") * 40},
        {"role": "user", "content": "Continue."},
    ]

    async def backend(request):
        if request.path == PATHS["chat"]:
            seen.append(await request.json())
            actions = [
                [(clm.EDIT, {"action": "cat"})],
                [
                    (
                        clm.EDIT,
                        {
                            "action": "sed",
                            "commands": [
                                {"op": "c", "match": "old-marker", "text": "kept summary"}
                            ],
                        },
                    )
                ],
                [],
            ]
            out = model_reply("chat", len(seen), actions[len(seen) - 1])
            if len(seen) == 1:
                # Make the first response's measured input leave little room for the tool result.
                out["usage"]["prompt_tokens"] = 92000
            return await reply(request, "chat", out, streaming)

    app.state.test_backend["handler"] = backend
    response = await client.post(
        PATHS["chat"], headers={"Authorization": "Bearer " + key["key"]}, json=body
    )
    assert response.status_code == 200, response.text
    assert len(seen) == 3
    assert "Middle of tool output omitted" in str(seen[1])
    assert "kept summary" in str(seen[2])
    assert "old-marker" not in str(seen[2]["messages"])
    assert not any(m.get("role") == "tool" for m in seen[2]["messages"])


def test_streamed_responses_budget_exhaustion_reports_terminal_context_error():
    from openviking_gateway.tool_protocols.responses import ResponsesProtocol

    adapter = ResponsesProtocol({"model": "test"})
    adapter.begin()
    (event,) = adapter.error("Context budget exhausted.", kind=clm_budget.EXHAUSTED)
    assert event["type"] == "response.failed"
    assert event["response"]["error"]["code"] == "context_length_exceeded"
