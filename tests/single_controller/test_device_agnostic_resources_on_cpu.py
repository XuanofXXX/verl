# Copyright (c) 2026 Google LLC. All rights reserved.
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
"""Resource discovery must not assume a specific accelerator vendor.

These tests pin down behaviour that is easy to regress by hardcoding ``"GPU"``/``"NPU"``.
They run without a Ray cluster and without an accelerator: the Ray state APIs and the
active platform are stubbed out.
"""

import pytest
import ray

from verl.single_controller.ray.base import RayResourcePool, ResourcePoolManager


class _FakePlatform:
    def __init__(self, resource_name, colocation=True):
        self._resource_name = resource_name
        self._colocation = colocation

    def ray_resource_name(self):
        return self._resource_name

    def supports_colocated_worker_groups(self):
        return self._colocation


# ---------------------------------------------------------------------------
# ResourcePoolManager._check_resource_available
# ---------------------------------------------------------------------------


def _manager(process_on_nodes):
    return ResourcePoolManager(resource_pool_spec={"pool": process_on_nodes}, mapping={})


def _stub_available_resources(monkeypatch, per_node):
    monkeypatch.setattr(
        ray._private.state,
        "available_resources_per_node",
        lambda: per_node,
        raising=False,
    )


@pytest.mark.parametrize("resource_name", ["GPU", "NPU", "TPU"])
def test_check_resource_available_counts_active_platform_resource(monkeypatch, resource_name):
    """The resource key comes from the platform, not from a hardcoded list."""
    monkeypatch.setattr(
        "verl.single_controller.ray.base.get_platform",
        lambda: _FakePlatform(resource_name),
    )
    _stub_available_resources(
        monkeypatch,
        {"node-a": {"CPU": 8, resource_name: 4}, "node-b": {"CPU": 8, resource_name: 4}},
    )

    _manager([4, 4])._check_resource_available()  # 8 available, 8 required


@pytest.mark.parametrize("resource_name", ["GPU", "NPU", "TPU"])
def test_check_resource_available_raises_on_shortfall(monkeypatch, resource_name):
    """A shortfall is reported for every accelerator, naming the resource involved."""
    monkeypatch.setattr(
        "verl.single_controller.ray.base.get_platform",
        lambda: _FakePlatform(resource_name),
    )
    _stub_available_resources(monkeypatch, {"node-a": {"CPU": 8, resource_name: 2}})

    with pytest.raises(ValueError, match=resource_name):
        _manager([8])._check_resource_available()


def test_check_resource_available_ignores_other_vendors_resources(monkeypatch):
    """Devices belonging to a different vendor must not be counted toward the requirement."""
    monkeypatch.setattr(
        "verl.single_controller.ray.base.get_platform",
        lambda: _FakePlatform("TPU"),
    )
    # A cluster advertising only GPUs cannot satisfy a TPU request, even though the
    # previous hardcoded lookup would have happily counted the 8 GPUs here.
    _stub_available_resources(monkeypatch, {"node-a": {"CPU": 8, "GPU": 8}})

    with pytest.raises(ValueError, match="TPU"):
        _manager([8])._check_resource_available()


# ---------------------------------------------------------------------------
# Colocation cap
# ---------------------------------------------------------------------------


def _use_platform(monkeypatch, platform):
    monkeypatch.setattr("verl.single_controller.ray.base.get_platform", lambda: platform)


def test_resource_pool_keeps_colocate_count_where_devices_are_shareable(monkeypatch):
    """Existing accelerators time-share, so the requested colocation must be preserved."""
    _use_platform(monkeypatch, _FakePlatform("GPU", colocation=True))

    assert RayResourcePool([4], max_colocate_count=3).max_colocate_count == 3


def test_resource_pool_caps_colocate_count_where_devices_are_exclusive(monkeypatch):
    """A device claimed by a single process cannot host several WorkerGroups."""
    _use_platform(monkeypatch, _FakePlatform("TPU", colocation=False))

    # Left at 3 this builds a placement group asking for 3 CPUs per exclusive chip,
    # which never becomes schedulable.
    assert RayResourcePool([4], max_colocate_count=3).max_colocate_count == 1


@pytest.mark.parametrize("colocation,expected", [(True, 3), (False, 1)])
def test_resource_pool_manager_matches_the_pool_it_creates(monkeypatch, colocation, expected):
    """The manager sizes bundles, so its cap has to agree with RayResourcePool's."""
    _use_platform(monkeypatch, _FakePlatform("GPU" if colocation else "TPU", colocation=colocation))

    manager = ResourcePoolManager(resource_pool_spec={"pool": [4]}, mapping={}, max_colocate_count=3)

    assert manager.max_colocate_count == expected


@pytest.mark.parametrize(
    "hosts,needed,expected",
    [
        (["zw05-40", "zw04-34", "zw05-82", "zw04-1764"], 2, ["zw04-1764", "zw04-34"]),
        (["zw04-1", "zw05-1", "zw05-2"], 2, ["zw05-1", "zw05-2"]),
        (["zw03-1", "zw05-1", "zw05-2", "zw04-1"], 3, ["zw05-1", "zw05-2", "zw03-1"]),
        (["unknown", "unknown", "zw05-1", "zw05-2"], 2, ["zw05-1", "zw05-2"]),
        (["zw04-1", "unknown"], 2, ["zw04-1", "unknown"]),
        ([None, None], 2, []),
        (["zw04-1", "zw04-2"], 1, []),
    ],
)
def test_site_preference_constrains_only_training_groups(monkeypatch, hosts, needed, expected):
    from types import SimpleNamespace

    from verl.single_controller.ray import base

    platform = _FakePlatform("GPU")
    platform.device_name = "cuda"
    _use_platform(monkeypatch, platform)
    nodes = {i: {"CPU": 24, "GPU": 8, **({f"verl_host:{host}": 1} if host else {})} for i, host in enumerate(hosts)}
    # Neither a partly occupied GPU node nor a CPU-starved node can fit a full group.
    nodes["busy"] = {"CPU": 24, "GPU": 7, "verl_host:aa-1": 1}
    nodes["small"] = {"CPU": 23, "GPU": 8, "verl_host:aa-2": 1}
    _stub_available_resources(monkeypatch, nodes)
    monkeypatch.setattr(base, "placement_group", lambda **kw: SimpleNamespace(ready=lambda: None, **kw))
    monkeypatch.setattr(base, "sort_placement_group_by_node_ip", lambda groups: groups)
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    # Only request a separate rollout pool when the fixture has spare whole nodes.
    pools = {"train": [8] * needed}
    if len(hosts) >= needed + 2:
        pools["rollout"] = [8, 8]
    manager = ResourcePoolManager(pools, {}, same_site_pool="train")
    manager.create_resource_pool()
    for name in pools:
        targets = expected if name == "train" else []
        groups = manager.resource_pool_dict[name].get_placement_groups()
        assert all(group.strategy == "STRICT_PACK" for group in groups)
        assert [key for g in groups for key in g.bundles[0] if key.startswith("verl_host:")] == [
            f"verl_host:{host}" for host in targets
        ]
        assert all(bundle == {"CPU": 3, "GPU": 1} for g in groups for bundle in g.bundles[1:])
