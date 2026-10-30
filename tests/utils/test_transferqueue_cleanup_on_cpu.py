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

"""Exercise delayed storage deletion with the real TQ index pool and storage."""

import asyncio
from types import SimpleNamespace

import pytest
from transfer_queue.client import AsyncTransferQueueClient
from transfer_queue.controller import PartitionIndexManager
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager, RoutingGroup
from transfer_queue.storage.simple_storage import StorageUnitData

from verl.utils.transferqueue_cleanup import _clear_samples_storage_first


class DelayedStorage(AsyncSimpleStorageManager):
    def __init__(self):
        self.storage_manager_id = "test"
        self.data = StorageUnitData(100)
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.failure = None

    def _group_by_hash(self, indexes):
        return {"unit": RoutingGroup(indexes, list(range(len(indexes))))}

    async def _clear_single_storage_unit(self, indexes, target_storage_unit=None):
        self.started.set()
        await self.resume.wait()
        if self.failure:
            raise self.failure
        self.data.clear(indexes)


class Client:
    client_id = "test"
    _controller = True

    def __init__(self):
        self.pool = PartitionIndexManager()
        self.storage_manager = DelayedStorage()
        self.old_index = self.pool.allocate_indexes("train")[0]
        self.metadata = SimpleNamespace(size=1, global_indexes=[self.old_index])
        self.storage_manager.data.put_data({"extra_fields": [{"reward_extra_info": {"acc": 0}}]}, [self.old_index])
        self.released = False

    async def async_kv_retrieve_meta(self, **kwargs):
        return self.metadata

    async def _clear_meta_in_controller(self, metadata):
        self.pool.release_indexes("train", metadata.global_indexes)
        self.released = True

    def write_new(self):
        index = self.pool.allocate_indexes("train")[0]
        self.storage_manager.data.put_data({"extra_fields": [{"reward_extra_info": {"acc": 1}}]}, [index])
        return index


@pytest.mark.parametrize("safe", [False, True])
def test_concurrent_producer_survives_delayed_clear(safe):
    async def run():
        client = Client()
        storage = client.storage_manager
        clear = asyncio.create_task(
            _clear_samples_storage_first(client, ["old"], "train")
            if safe
            else AsyncTransferQueueClient.async_clear_samples(client, client.metadata)
        )
        try:
            await asyncio.wait_for(storage.started.wait(), 5)
            # A real concurrent task allocates and writes while deletion is delayed.
            new_index = client.write_new()
        finally:
            storage.resume.set()
            await clear
        if safe:
            assert new_index != client.old_index
            assert (
                storage.data.get_data(["extra_fields"], [new_index])["extra_fields"][0]["reward_extra_info"]["acc"] == 1
            )
            assert client.pool.allocate_indexes("train")[0] == client.old_index
        else:
            # Establish that the same schedule reproduces the original data loss.
            assert new_index == client.old_index
            with pytest.raises(KeyError):
                storage.data.get_data(["extra_fields"], [new_index])

    asyncio.run(run())


@pytest.mark.parametrize("failure", [RuntimeError("storage failed"), TimeoutError("uncertain delete")])
def test_failed_delete_does_not_release_index(failure):
    async def run():
        client = Client()
        client.storage_manager.failure = failure
        client.storage_manager.resume.set()
        with pytest.raises(type(failure), match=str(failure)):
            await _clear_samples_storage_first(client, ["old"], "train")
        assert not client.released
        assert client.write_new() != client.old_index

    asyncio.run(run())


def test_cancelled_delete_does_not_release_index():
    async def run():
        client = Client()
        task = asyncio.create_task(_clear_samples_storage_first(client, ["old"], "train"))
        await asyncio.wait_for(client.storage_manager.started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not client.released
        assert client.write_new() != client.old_index

    asyncio.run(run())


def test_empty_metadata_does_not_clear():
    async def run():
        client = Client()
        client.metadata.size = 0
        await _clear_samples_storage_first(client, ["missing"], "train")
        assert not client.released
        assert not client.storage_manager.started.is_set()

    asyncio.run(run())
