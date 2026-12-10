# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Require controller confirmation before V1 publishes completed rollout groups."""

import asyncio
import logging
import time
from types import MethodType
from uuid import uuid4

import zmq
from transfer_queue.storage.managers import base
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, create_zmq_socket

logger = logging.getLogger(__name__)
_NOTIFY_ATTEMPTS = 3


async def _notify_and_wait(manager, request_msg: list) -> None:
    # Run on the storage manager's dedicated notify loop, just like the original
    # method. Keep the keys owned by this producer until notification settles.
    if manager.controller_info is None:
        raise RuntimeError("TransferQueue data notification requires a controller")
    request = ZMQMessage.deserialize(request_msg)
    context = (
        f"request_id={request.request_id}, manager={manager.storage_manager_id}, "
        f"controller={manager.controller_info.to_addr('request_handle_socket')}, "
        f"partition={request.body['partition_id']}, "
        f"indexes={request.body['global_indexes'][:8]}, "
        f"fields={list(request.body['field_schema'])}"
    )
    for attempt in range(1, _NOTIFY_ATTEMPTS + 1):
        sock = create_zmq_socket(
            ctx=manager.zmq_context,
            socket_type=zmq.DEALER,
            ip=manager.controller_info.ip,
            identity=f"{manager.storage_manager_id}-notify-{uuid4().hex[:8]}".encode(),
        )
        started = time.monotonic()
        phase = "connect/send"
        try:
            sock.setsockopt(zmq.LINGER, 0)
            # Without IMMEDIATE, send succeeds before a TCP/ZMTP connection
            # exists. A failed handshake then misleadingly looks like a lost ACK.
            sock.setsockopt(zmq.IMMEDIATE, 1)
            sock.connect(manager.controller_info.to_addr("request_handle_socket"))
            # Bound send as well as receive. Retrying the same readiness update
            # is idempotent while these indexes still belong to the rollout.
            async with asyncio.timeout(base.TQ_DATA_UPDATE_RESPONSE_TIMEOUT):
                await sock.send_multipart(request_msg)
                phase = "receive ACK"
                reply = ZMQMessage.deserialize(await sock.recv_multipart(copy=False))
            if reply.request_type != ZMQRequestType.NOTIFY_DATA_UPDATE_ACK:
                raise RuntimeError(f"Unexpected TransferQueue data notification reply: {reply.request_type}; {context}")
            if reply.body.get("success") is not True:
                raise RuntimeError(f"TransferQueue controller rejected data notification; {context}")
            return
        except TimeoutError:
            elapsed = time.monotonic() - started
            failure = (
                f"phase={phase}, elapsed={elapsed:.3f}s, deadline={base.TQ_DATA_UPDATE_RESPONSE_TIMEOUT}s; {context}"
            )
            if attempt == _NOTIFY_ATTEMPTS:
                raise TimeoutError(
                    f"TransferQueue data notification ACK timed out after {attempt} attempts; {failure}"
                ) from None
            logger.warning("Retrying TransferQueue data notification after ACK timeout (%s); %s", attempt, failure)
        finally:
            sock.close(linger=0)


def require_data_update_ack(manager) -> None:
    """Make notification failures propagate through async_put and V1's session tasks.

    TransferQueue 0.1.10 logs ACK timeouts and returns normally, and does not
    inspect the ACK's success flag. Override only this worker's manager instance;
    notify_data_update still handles schema normalization and loop affinity.
    """
    if manager.controller_info is None:
        raise RuntimeError("TransferQueue data notification requires a controller")
    manager._notify_and_wait = MethodType(_notify_and_wait, manager)
