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


def freeze_shared_experts(model):
    """Pre-wrap hook freezing shared expert MLPs and gates, including VLM language models.

    Requires shared experts on the local pipeline stage; fail rather than silently
    launching an unfrozen experiment when the model or parameter layout differs.
    """
    chunks = model if isinstance(model, (list, tuple)) else [model]
    matched = []
    for chunk_index, chunk in enumerate(chunks):
        for name, param in chunk.named_parameters():
            if "shared_experts" in name.split("."):
                matched.append((f"chunk{chunk_index}.{name}", param))
    if not matched:
        raise ValueError(
            "freeze_shared_experts requested but no shared_experts parameters found on this pipeline stage"
        )
    for name, param in matched:
        param.requires_grad_(False)
        print(f"[freeze_shared_experts] {name}: {param.numel()} local elements", flush=True)
    print(
        f"[freeze_shared_experts] frozen {len(matched)} parameter tensors, "
        f"{sum(param.numel() for _, param in matched)} local elements (including gates)",
        flush=True,
    )
    return model
