import asyncio

import pytest
from aiohttp import web
from conftest import serve_gateway
from test_app import completion, tool_call

from openviking_gateway.protocols import SSEDecoder
from openviking_gateway.state_store import get_state
from openviking_gateway.storage import digest

PATH = "/v1/chat/completions"
SESSION = "step-views"


def session_headers(key, session=SESSION):
    return {"Authorization": "Bearer " + key["key"], "X-OpenViking-Session": session}


def user(text):
    return {"role": "user", "content": text}


def answer(text):
    return {"role": "assistant", "content": text}


async def read_views(app, session=SESSION):
    return (
        await get_state(
            app.state.store.state,
            digest("tenant\0alice\0chat"),
            "step-views:" + digest(session),
        )
    ).value


async def test_step_views_save_at_tool_handoff_and_ignore_client_fold(running_gateway):
    app, client, _, key, _, writes = running_gateway
    sent = []
    calls = {
        "role": "assistant",
        "content": "Checking the files",
        "tool_calls": [tool_call("client_read", "read-1")],
    }
    calls_next = {**calls, "tool_calls": [tool_call("client_read", "read-2")]}

    async def backend(request):
        if request.path != PATH:
            return None
        sent.append((await request.json())["messages"])
        state = await read_views(app)
        assert state["pending"]["model_view"] == sent[-1]
        if len(sent) <= 2:
            return web.json_response(
                completion(calls if len(sent) == 1 else calls_next, "tool_calls")
            )
        return web.json_response(completion(answer("Done")))

    app.state.test_backend["handler"] = backend
    headers = session_headers(key)
    start = [user("Inspect the original project")]
    first = await client.post(PATH, headers=headers, json={"model": "model", "messages": start})
    assert first.status_code == 200, first.text
    saved = (await read_views(app))["current"]
    assert saved["user_view"] == [*start, calls]
    assert saved["model_view"] == [*sent[0], calls]
    assert "Memory data" in str(sent[0])
    assert not writes  # No turn-level archive yet.

    result_one = {"role": "tool", "tool_call_id": "read-1", "content": "Original full tool output"}
    folded = [user("Client synthesized history"), result_one]
    second = await client.post(PATH, headers=headers, json={"model": "model", "messages": folded})
    assert second.status_code == 200, second.text
    assert sent[1] == [*saved["model_view"], result_one]
    saved = (await read_views(app))["current"]
    assert saved["user_view"] == [*start, calls, result_one, calls_next]
    assert not writes

    result_two = {"role": "tool", "tool_call_id": "read-2", "content": "New tool output"}
    request = [
        user("Client summary"),
        calls,
        {**result_one, "content": "(client folded this output)"},
        calls_next,
        result_two,
    ]
    third = await client.post(PATH, headers=headers, json={"model": "model", "messages": request})
    assert third.status_code == 200, third.text
    assert sent[2] == [*saved["model_view"], result_two]
    saved = (await read_views(app))["current"]
    assert saved["user_view"][-2:] == [result_two, answer("Done")]
    assert saved["model_view"] == [*sent[2], answer("Done")]
    assert writes and "Original full tool output" in str(writes)


async def test_compacted_model_view_survives_restart(tmp_path, gateway_backend, gateway_config):
    sent = []

    async def backend(request):
        if request.path != PATH:
            return None
        payload = await request.json()
        sent.append(payload["messages"])
        response = "A short gateway summary" if "summar" in str(payload["messages"][-1]).lower() else "OK"
        return web.json_response(completion(answer(response)))

    gateway_backend[3]["handler"] = backend
    async with serve_gateway(tmp_path, gateway_backend, gateway_config) as (app, client, admin, key, *_):
        policy = await client.put(
            "/admin/policies/default",
            headers=admin,
            json={
                "name": "Compact",
                "capture": False,
                "recall": False,
                "profile": False,
                "gateway_tools": False,
                "context_window": 1024,
                "compaction_threshold": 0.5,
            },
        )
        assert policy.status_code == 200, policy.text
        headers = session_headers(key)
        long_message = user("source fact " * 310)
        first = await client.post(
            PATH,
            headers=headers,
            json={"model": "model", "messages": [long_message, answer("Earlier"), user("Start now")]},
        )
        assert first.status_code == 200, first.text
        assert len(sent) == 2
        state = (await read_views(app))["current"]
        assert long_message in state["user_view"]
        assert "A short gateway summary" in str(state["model_view"])
        assert long_message not in state["model_view"]

    async with serve_gateway(tmp_path, gateway_backend, gateway_config) as (_, client, *_):
        new = user("Keep going")
        response = await client.post(PATH, headers=headers, json={"model": "model", "messages": [new]})
        assert response.status_code == 200, response.text
        assert sent[-1] == [*state["model_view"], new]


@pytest.mark.parametrize("stream", [False, True])
async def test_step_retry_does_not_call_model_again(running_gateway, stream):
    app, client, _, key, seen, _ = running_gateway
    body = {"model": "model", "messages": [user("Do this once")], "stream": stream}
    headers = session_headers(key)
    first = await client.post(PATH, headers=headers, json=body)
    assert first.status_code == 200, first.text
    saved = await read_views(app)
    count = len([item for item in seen if item[0] == PATH])
    retry = await client.post(PATH, headers=headers, json=body)
    assert retry.status_code == 200, retry.text
    assert len([item for item in seen if item[0] == PATH]) == count
    assert await read_views(app) == saved
    if stream:
        events = [SSEDecoder.data(frame) for frame in SSEDecoder().feed(retry.content)]
        assert any(
            event and event["choices"][0]["delta"].get("content") == "hello" for event in events
        )
        assert retry.content.endswith(b"data: [DONE]\n\n")
    else:
        assert retry.json() == first.json()


async def test_concurrent_step_and_failed_upstream_leave_history_consistent(running_gateway):
    app, client, _, key, _, _ = running_gateway
    entered, release = asyncio.Event(), asyncio.Event()
    forwarded = []

    async def backend(request):
        if request.path != PATH:
            return None
        messages = (await request.json())["messages"]
        forwarded.append(messages)
        if len(forwarded) == 1:
            entered.set()
            await release.wait()
            return web.json_response({"error": "retryable upstream failure"}, status=503)
        return web.json_response(completion(answer("Success")))

    app.state.test_backend["handler"] = backend
    headers = session_headers(key)
    body = {"model": "model", "messages": [user("Run one step")]}
    task = asyncio.create_task(client.post(PATH, headers=headers, json=body))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        conflict = await client.post(PATH, headers=headers, json=body)
        assert conflict.status_code == 409, conflict.text
    finally:
        release.set()
        failed = await task
    assert failed.status_code == 503, failed.text
    assert (await read_views(app)) == {"current": {}}
    retry = await client.post(PATH, headers=headers, json=body)
    assert retry.status_code == 200, retry.text
    assert len(forwarded) == 2
    assert forwarded[0] == forwarded[1]
    assert (await read_views(app))["current"]["user_view"] == [*body["messages"], answer("Success")]
