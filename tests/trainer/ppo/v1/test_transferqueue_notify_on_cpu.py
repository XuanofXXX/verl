# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise real TQ notification serialization and V1 terminal group publication."""

import asyncio
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf
from transfer_queue.storage.managers.base import StorageManager
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

from verl.utils import transferqueue_notify as notify


def make_manager():
    manager = SimpleNamespace(
        storage_manager_id="test",
        zmq_context=None,
        controller_info=SimpleNamespace(ip="127.0.0.1", to_addr=lambda _: "inproc://test"),
        _notify_loop=asyncio.get_running_loop(),
    )
    manager.notify_data_update = MethodType(StorageManager.notify_data_update, manager)
    notify.require_data_update_ack(manager)
    return manager


def make_socket(outcome):
    reply = ZMQMessage.create(
        request_type=ZMQRequestType.NOTIFY_DATA_UPDATE_ACK,
        sender_id="controller",
        body={"success": outcome},
    ).serialize()
    return SimpleNamespace(
        setsockopt=Mock(),
        connect=Mock(),
        close=Mock(),
        send_multipart=AsyncMock(),
        recv_multipart=AsyncMock(side_effect=TimeoutError()) if outcome == "timeout" else AsyncMock(return_value=reply),
    )


@pytest.mark.parametrize("outcomes", [[True], ["timeout", True], ["timeout"] * 3, [False]])
def test_notify_requires_successful_ack(monkeypatch, outcomes):
    async def run():
        sockets = [make_socket(outcome) for outcome in outcomes]
        monkeypatch.setattr(notify, "create_zmq_socket", Mock(side_effect=sockets))
        manager = make_manager()
        coroutine = manager.notify_data_update("train", [7], {"extra_fields": {"per_sample_shapes": [()]}})
        if outcomes[-1] == "timeout":
            with pytest.raises(TimeoutError, match="3 attempts.*partition=train.*extra_fields"):
                await coroutine
        elif outcomes[-1] is False:
            with pytest.raises(RuntimeError, match="controller rejected"):
                await coroutine
        else:
            await coroutine
        for sock in sockets:
            sock.close.assert_called_once_with(linger=0)
            request = ZMQMessage.deserialize(sock.send_multipart.call_args.args[0])
            assert request.body["field_schema"]["extra_fields"]["per_sample_shapes"] == {7: []}

    asyncio.run(run())


def test_cancellation_closes_socket_without_retry(monkeypatch):
    async def run():
        sock = make_socket(True)
        sock.recv_multipart = AsyncMock(side_effect=asyncio.CancelledError())
        factory = Mock(return_value=sock)
        monkeypatch.setattr(notify, "create_zmq_socket", factory)
        with pytest.raises(asyncio.CancelledError):
            await make_manager().notify_data_update("train", [7], {"extra_fields": {}})
        assert factory.call_count == 1
        sock.close.assert_called_once_with(linger=0)

    asyncio.run(run())


def test_v1_worker_installs_ack_guard(monkeypatch):
    from verl.trainer.ppo.v1 import agent_loop_tq as module

    async def run():
        manager = make_manager()
        worker_cls = module.AgentLoopWorkerTQ.__ray_metadata__.modified_class
        monkeypatch.setattr(module.AgentLoopWorker, "__init__", lambda self: None)
        monkeypatch.setattr(module.tq, "init", Mock())
        monkeypatch.setattr(module.tq, "get_client", lambda: SimpleNamespace(storage_manager=manager))
        guard = Mock(wraps=notify.require_data_update_ack)
        monkeypatch.setattr(module, "require_data_update_ack", guard)
        worker_cls()
        guard.assert_called_once_with(manager)

    asyncio.run(run())


@pytest.mark.parametrize(
    "outcomes,terminal", [(["timeout"] * 3, "failure"), ([False], "failure"), (["timeout", True], "finished")]
)
def test_v1_group_cannot_finish_without_ack(monkeypatch, outcomes, terminal):
    from verl.trainer.ppo.v1 import agent_loop_tq as module

    async def run():
        sockets = [make_socket(outcome) for outcome in outcomes]
        monkeypatch.setattr(notify, "create_zmq_socket", Mock(side_effect=sockets))
        manager = make_manager()
        tags = []

        async def put(*, tag, **kwargs):
            tags.append(tag)

        async def session(*args, **kwargs):
            # Use the actual notification path called by storage put_data.
            await manager.notify_data_update("train", [7], {"extra_fields": {}})

        monkeypatch.setattr(module.tq, "async_kv_put", put)
        worker = SimpleNamespace(
            config=OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 1}}}),
            _run_agent_loop=session,
        )
        cls = module.AgentLoopWorkerTQ.__ray_metadata__.modified_class
        await cls._run_prompt(worker, {"uid": "test"}, {}, {"validate": False})
        assert [tag["status"] for tag in tags] == ["running", terminal]
        assert tags[-1]["failed_sessions"] == (terminal == "failure")
        if terminal == "failure":
            assert "notification" in tags[-1]["error"]

    asyncio.run(run())


def test_silent_controller_hits_deadline(monkeypatch):
    async def run():
        sock = make_socket(True)

        async def never_reply(**kwargs):
            await asyncio.Event().wait()

        sock.recv_multipart = never_reply
        monkeypatch.setattr(notify, "create_zmq_socket", Mock(return_value=sock))
        monkeypatch.setattr(notify.base, "TQ_DATA_UPDATE_RESPONSE_TIMEOUT", 0.01)
        with pytest.raises(TimeoutError, match="3 attempts"):
            await make_manager().notify_data_update("train", [7], {"extra_fields": {}})
        assert sock.send_multipart.await_count == 3
        assert sock.close.call_count == 3

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["success", "disconnected", "no_ack", "reject"])
def test_real_tcp_distinguishes_connection_failure_from_missing_ack(monkeypatch, mode):
    import zmq
    import zmq.asyncio

    async def run():
        ctx = zmq.asyncio.Context()
        router = ctx.socket(zmq.ROUTER)
        port = router.bind_to_random_port("tcp://127.0.0.1")
        if mode == "disconnected":
            router.close(0)
        manager = make_manager()
        manager.zmq_context = ctx
        manager.controller_info.to_addr = lambda _: f"tcp://127.0.0.1:{port}"
        monkeypatch.setattr(notify.base, "TQ_DATA_UPDATE_RESPONSE_TIMEOUT", 1)
        monkeypatch.setattr(notify, "_NOTIFY_ATTEMPTS", 1)
        received = []

        async def respond():
            frames = await router.recv_multipart()
            request = ZMQMessage.deserialize(frames[1:])
            received.append(request)
            if mode == "no_ack":
                return
            ack = ZMQMessage.create(
                request_type=ZMQRequestType.NOTIFY_DATA_UPDATE_ACK,
                sender_id="controller",
                body={"success": mode != "reject"},
            )
            await router.send_multipart([frames[0], *ack.serialize()])

        server = asyncio.create_task(respond()) if mode != "disconnected" else None
        try:
            task = manager.notify_data_update("train", [7], {"extra_fields": {}})
            if mode == "disconnected":
                with pytest.raises(TimeoutError, match="phase=connect/send"):
                    await task
            elif mode == "no_ack":
                with pytest.raises(TimeoutError, match="phase=receive ACK"):
                    await task
                assert len(received) == 1
            elif mode == "reject":
                with pytest.raises(RuntimeError, match="controller rejected"):
                    await task
            else:
                await task
                assert received[0].body["global_indexes"] == [7]
        finally:
            if server:
                server.cancel()
                await asyncio.gather(server, return_exceptions=True)
            router.close(0)
            ctx.term()

    asyncio.run(run())
