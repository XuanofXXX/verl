# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Resolve user-facing HF layer selections to global Megatron positions."""


def resolve_rollout_layers(rollout_layers, naive_layers, hf_config, tf_config):
    """None/None keeps full R3; one omitted list is the other's complement.

    Indices are zero-based logical HF layers, including dense layers (which
    have no router). Returned positions are global, independent of PP/VPP.
    """
    if rollout_layers is None and naive_layers is None:
        return None
    count = hf_config.num_hidden_layers
    universe = set(range(count))

    def validate(values):
        if values is None:
            return None
        values = list(values)
        if any(type(i) is not int or i not in universe for i in values):
            raise ValueError(f"Router layer indices must be integers in [0, {count})")
        if len(set(values)) != len(values):
            raise ValueError("Duplicate router layer indices")
        return set(values)

    rollout, naive = validate(rollout_layers), validate(naive_layers)
    if rollout is None:
        rollout = universe - naive
    if naive is None:
        naive = universe - rollout
    if rollout & naive or rollout | naive != universe:
        raise ValueError("rollout_layers and naive_layers must partition all HF logical layers")
    if tf_config.num_layers == count:
        return frozenset(rollout)
    pattern = getattr(tf_config, "hybrid_layer_pattern", None)
    if (
        getattr(hf_config, "model_type", None) == "bailing_hybrid"
        and tf_config.num_layers == 2 * count
        and isinstance(pattern, str)
        and len(pattern) == 2 * count
        and all(pattern[i] in "K+" and pattern[i + 1] in "-E" for i in range(0, len(pattern), 2))
    ):
        return frozenset(2 * i + 1 for i in rollout)
    raise ValueError("Unsupported HF-to-Megatron layer layout for selective R3")
