# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only vLLM hooks: preserve native routing and force fixed tokens."""

import re
from pathlib import Path

import torch
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import LogitsProcessor

from .common import ResponseCapture, check_router_weights, checkpoint_identity


class FixedTokensProcessor(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.requests = {}

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        def make_state(params, prompt_ids, output_ids):
            tokens = (params.extra_args or {}).get("margin_fixed_tokens")
            return None if tokens is None else {"tokens": tokens, "outputs": output_ids}

        process_dict_updates(self.requests, batch_update, make_state)

    def apply(self, logits):
        for row, state in self.requests.items():
            step = len(state["outputs"])
            logits[row].fill_(float("-inf"))
            logits[row, state["tokens"][step]] = 0
        return logits


class MarginCaptureExtension:
    def begin_margin_capture(self, sample, model, output):
        if not hasattr(self, "margin_modules"):
            self.margin_modules = {}
            self.margin_weight_checks = {}
            self.margin_gate_inputs = {}
            self.margin_capture = None
            for name, module in self.model_runner.get_model().named_modules():
                if type(module).__name__ != "BailingMoeV3MoE":
                    continue
                layer = int(re.search(r"layers\.(\d+)", name).group(1))
                runner = module.experts
                if runner.routed_experts.quant_method.is_monolithic or runner.router.eplb_state is not None:
                    raise ValueError("Capture requires non-monolithic routing without EPLB")
                self.margin_modules[layer] = module
                self.margin_weight_checks[layer] = check_router_weights(
                    model, layer, module.gate.weight, module.gate.expert_bias
                )

                def gate_hook(gate, args, output, _layer=layer):
                    if self.margin_capture is not None:
                        self.margin_gate_inputs[_layer] = args[0]

                module.gate.register_forward_hook(gate_hook)
                original = runner.router.select_experts

                def select(*args, _original=original, _layer=layer, _module=module, **kwargs):
                    weights, indices = _original(*args, **kwargs)
                    if self.margin_capture is not None:
                        logits = kwargs["router_logits"] if "router_logits" in kwargs else args[1]
                        hidden = self.margin_gate_inputs.pop(_layer)
                        self.margin_capture.record(_layer, logits, indices, hidden, _module.gate.expert_bias)
                    return weights, indices

                runner.router.select_experts = select
            if len(self.margin_modules) != 23:
                raise ValueError(f"Expected 23 Ling MoE layers, got {sorted(self.margin_modules)}")
        self.margin_capture = ResponseCapture(sample, self.margin_modules)
        self.margin_output = output
        self.margin_metadata = {
            "engine": "vllm_decode",
            "checkpoint": str(Path(model).resolve()),
            "checkpoint_identity": checkpoint_identity(model),
            "weight_checks": self.margin_weight_checks,
            "fp32_matmul_precision": torch.get_float32_matmul_precision(),
            "world_size": 1,
            "scores": "CUDA torch.sigmoid(native FP32 logits) + native expert_bias; fused internals reconstructed",
        }
        return {"layers": len(self.margin_modules), "sample": sample["id"]}

    def end_margin_capture(self):
        payload = self.margin_capture.finish(self.margin_metadata)
        torch.save(payload, self.margin_output)
        self.margin_capture = None
        self.margin_gate_inputs.clear()
        return {"saved": self.margin_output, "positions": len(payload["positions"])}
