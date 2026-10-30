# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Storage-first cleanup for V1's single-consumer TransferQueue lifecycle.

TransferQueue 0.1.10 releases controller indexes before deleting storage. A concurrent
rollout can reuse an index and have its new data deleted by the old clear request.
Keep indexes reserved until every storage deletion has acknowledged success.
"""

import asyncio

import transfer_queue as tq
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager


async def _clear_samples_storage_first(client, keys: list[str], partition_id: str) -> None:
    metadata = await client.async_kv_retrieve_meta(keys=keys, partition_id=partition_id, create=False)
    if metadata.size == 0:
        return
    manager = client.storage_manager
    if isinstance(manager, AsyncSimpleStorageManager):
        # 0.1.10's clear_data logs and suppresses per-unit failures. Await all units
        # and propagate failures instead: failed/uncertain deletion must never free
        # an index. Do not retry automatically after a transport timeout.
        routing = manager._group_by_hash(metadata.global_indexes)
        results = await asyncio.gather(
            *(
                manager._clear_single_storage_unit(group.global_indexes, target_storage_unit=unit)
                for unit, group in routing.items()
            ),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
    else:
        await manager.clear_data(metadata)
    # Releasing indexes is the LAST action. Producers can now safely reuse them.
    await client._clear_meta_in_controller(metadata)


def kv_clear_storage_first(*, keys: list[str] | str, partition_id: str) -> None:
    """Delete settled V1 samples, then release their indexes for reuse.

    The trainer is the sole cleanup owner; callers must wait for all writers of
    these keys to settle. This does not support concurrent clears of the same keys
    or writes to the keys being deleted. Other keys may be produced concurrently.
    Use the client's own event loop to keep its ZMQ transports on the same loop.
    """
    if isinstance(keys, str):
        keys = [keys]
    if not keys:
        return
    client = tq.get_client()
    coroutine = _clear_samples_storage_first(client, keys, partition_id)
    try:
        future = asyncio.run_coroutine_threadsafe(coroutine, client._loop)
    except RuntimeError:
        coroutine.close()
        raise
    future.result()
