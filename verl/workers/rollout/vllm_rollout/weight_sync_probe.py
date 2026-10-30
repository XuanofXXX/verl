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

"""Opt-in, sampled readback of Qwen3.5 weights after a complete IPC reload.

Enable VERL_WEIGHT_SYNC_VERIFY=1 in the Ray runtime environment. This checks
received HF tensors against live vLLM parameters, not the upstream exporter.
Packed projections and experts are deliberately outside this probe's coverage.
"""

import json
import os

import torch


class WeightSyncProbe:
    SUFFIXES = (
        ".mlp.gate.weight",
        ".mlp.shared_expert_gate.weight",
        ".linear_attn.A_log",
        ".linear_attn.dt_bias",
        ".linear_attn.norm.weight",
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
    )

    def __init__(self, model, tp_rank: int, tp_size: int, samples: int = 128):
        if not 0 <= tp_rank < tp_size or samples < 1:
            raise ValueError("Invalid weight-sync probe rank or sample count")
        self.model = model
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.samples = samples
        self.expected = {}
        self.errors = []

    @staticmethod
    def _local_name(name, params):
        candidates = [name]
        if name.startswith("model.language_model."):
            suffix = name.removeprefix("model.language_model.")
            candidates.extend(["language_model.model." + suffix, "model." + suffix])
        return next((candidate for candidate in candidates if candidate in params), None)

    @torch.no_grad()
    def capture(self, weights):
        """Snapshot before load_weights, while the received IPC bucket is valid."""
        params = dict(self.model.named_parameters())
        for name, incoming in weights:
            if name.startswith("mtp.") or not name.endswith(self.SUFFIXES):
                continue
            local_name = self._local_name(name, params)
            if local_name is None:
                self.errors.append(f"No live parameter for {name} (probe requires rollout PP=1)")
                continue
            param = params[local_name]
            expected = incoming
            if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")):
                if incoming.ndim != 1 or incoming.shape[0] % self.tp_size:
                    self.errors.append(f"Invalid TP shape for {name}: {tuple(incoming.shape)}")
                    continue
                expected = incoming.chunk(self.tp_size, dim=0)[self.tp_rank]
            if expected.shape != param.shape:
                self.errors.append(f"Shape mismatch for {name}: {tuple(expected.shape)} != {tuple(param.shape)}")
                continue
            indices = torch.linspace(
                0, expected.numel() - 1, min(self.samples, expected.numel()), device=expected.device
            ).long()
            # Clone away from the reused IPC buffer and allow the loader's dtype cast.
            values = expected.reshape(-1)[indices].to(dtype=param.dtype).cpu().clone()
            self.expected[local_name] = (indices.cpu(), values, tuple(param.shape))

    @torch.no_grad()
    def finish(self):
        """Read back AFTER all buckets and post-load transforms, then fail loudly.

        Never raise a mismatch inside the bucket callback: the sender is waiting
        for its ACK there. The caller must invoke this after receive_weights.
        """
        params = dict(self.model.named_parameters())
        mismatches = []
        checked = 0
        required = {
            name
            for name in params
            if name.endswith(self.SUFFIXES) and not name.startswith("mtp.") and ".mtp." not in name
        }
        for name in sorted(required - self.expected.keys()):
            self.errors.append(f"No received weight captured for live parameter: {name}")
        for name, (indices, expected, shape) in self.expected.items():
            param = params.get(name)
            if param is None or tuple(param.shape) != shape:
                self.errors.append(f"Parameter disappeared or changed shape after loading: {name}")
                continue
            actual = param.detach().reshape(-1)[indices.to(param.device)].cpu()
            checked += actual.numel()
            if not torch.isfinite(actual).all() or not torch.equal(actual, expected):
                mismatches.append({"name": name, "max_abs": (actual.float() - expected.float()).abs().max().item()})
        result = {
            "pid": os.getpid(),
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "parameters": len(self.expected),
            "sampled_elements": checked,
            "mismatches": mismatches,
            "errors": self.errors,
            "scope": "received_vs_loaded_sampled_router_gdn_norm",
        }
        print("[WEIGHT_SYNC_VERIFY] " + json.dumps(result), flush=True)
        if not checked or mismatches or self.errors:
            raise RuntimeError("Weight sync readback failed; see [WEIGHT_SYNC_VERIFY]")
        return result
