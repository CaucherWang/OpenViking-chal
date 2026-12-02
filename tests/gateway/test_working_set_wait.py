import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openviking_gateway import clm
from openviking_gateway.client import VikingError
from openviking_gateway.kernel import Budget
from openviking_gateway.tool_loop import HiddenToolLoop


async def test_working_set_waits_for_commit_before_model_continuation():
    release = asyncio.Event()
    entered = asyncio.Event()
    writes = []
    visible = []

    async def request(method, path, key, body, *, timeout):
        assert timeout == 300
        assert body["wait"] and body["defer_processing"]
        writes.append(body["content"])
        entered.set()
        await release.wait()

    store = clm.WorkingSet(SimpleNamespace(request=request))
    gate = SimpleNamespace(
        budget=Budget(0.05),
        prepared=SimpleNamespace(save_working_context=lambda text: store.save("key", "uri", text)),
    )

    async def continuation():
        async with gate.budget.limit():
            body = {
                "messages": [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "obsolete detail"},
                    {"role": "user", "content": "continue"},
                ]
            }
            candidate, _ = await clm.edit(
                body,
                "chat",
                {"action": "sed", "commands": [{"op": "c", "start": 2, "text": "edited"}]},
                {},
                32000,
                save=lambda text: HiddenToolLoop.save_working_context(gate, text),
            )
            visible.extend(candidate)

    task = asyncio.create_task(continuation())
    await asyncio.wait_for(entered.wait(), 1)
    await asyncio.sleep(0.12)
    assert not task.done() and not visible
    release.set()
    await task
    assert [m["content"] for m in visible] == ["task", "edited", "continue"]
    assert len(writes) == 1 and "edited" in writes[-1]


async def test_working_set_cancellation_releases_writer_without_replaying():
    entered = asyncio.Event()

    async def request(method, path, key, body, *, timeout):
        entered.set()
        if body["content"] == "first":
            await asyncio.Future()

    client = SimpleNamespace(request=AsyncMock(side_effect=request))
    store = clm.WorkingSet(client)
    first = asyncio.create_task(store.save("key", "uri", "first"))
    await entered.wait()
    second = asyncio.create_task(store.save("key", "uri", "second"))
    await asyncio.sleep(0)
    assert client.request.await_count == 2
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await second
    assert client.request.await_count == 2


@pytest.mark.parametrize(
    "reason", ["openviking_http_409", "openviking_timeout", "openviking_unavailable"]
)
async def test_unanswered_working_set_write_is_not_replayed(reason):
    client = SimpleNamespace(request=AsyncMock(side_effect=VikingError(reason)))
    with pytest.raises(ValueError):
        await clm.WorkingSet(client).save("key", "uri", "edited")
    client.request.assert_awaited_once()


async def test_closing_a_cli_file_forgets_its_reply_only_after_ov_confirms():
    from openviking_gateway.clm_cli import LiveContextCLI

    client = SimpleNamespace(request=AsyncMock(side_effect=[
        VikingError("openviking_timeout"), VikingError("openviking_http_404", 404)
    ]))
    cli = LiveContextCLI(clm.WorkingSet(client), None)
    handoff = SimpleNamespace(scope="s", session="one", anchors=("reply",), key="key", uri="viking://file")
    cli.by_reply["s", "one", "reply"] = handoff
    with pytest.raises(VikingError):
        await cli.close(handoff)
    assert cli.active(handoff)
    await cli.close(handoff)
    assert not cli.active(handoff)
    assert all(call.kwargs["timeout"] == clm.WORKING_FILE_TIMEOUT for call in client.request.await_args_list)
