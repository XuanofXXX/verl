# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Cross-run cache for text trajectories generated entirely by policy version zero."""

import asyncio
import hashlib
import json
import logging
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from omegaconf import DictConfig, OmegaConf

from verl.experimental.agent_loop import AgentLoopOutput

logger = logging.getLogger(__name__)


def _json_default(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported cache input: {type(value)}")


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, default=_json_default, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _model_version(path):
    """Identify local checkpoints without rereading tens of GB of weights."""
    root = Path(path).expanduser().resolve()
    suffixes = {".safetensors", ".bin", ".distcp", ".json", ".jinja", ".model", ".pt", ".txt"}
    files = [root] if root.is_file() else [f for f in sorted(root.iterdir()) if f.suffix in suffixes]
    stamps = []
    for file in files:
        stat = file.stat()
        stamps.append((file.name, stat.st_size, stat.st_mtime_ns))
    if not stamps:
        raise ValueError(f"No model or tokenizer files found at {root}")
    return str(root), stamps


def initial_cache_directory(config: DictConfig) -> str | None:
    """Only the initial model and inference configuration belong in this namespace."""
    root = config.trainer.v1.get("initial_rollout_cache_dir")
    if not root:
        return None
    if OmegaConf.select(config, "skip.rollout_tq.enable", default=False):
        raise ValueError("Disable skip.rollout_tq when using initial_rollout_cache_dir to preserve async warmup")
    try:
        model = config.actor_rollout_ref.model
        rollout = config.actor_rollout_ref.rollout
        megatron = OmegaConf.select(config, "actor_rollout_ref.actor.megatron") or {}
        paths = {model.path, model.get("tokenizer_path"), model.get("hf_config_path"), model.get("lora_adapter_path")}
        if megatron.get("use_dist_checkpointing"):
            paths.add(megatron["dist_checkpointing_path"])
        settings = {
            "model": [_model_version(path) for path in sorted(filter(None, paths))],
            "config": {
                k: model.get(k)
                for k in (
                    "path",
                    "revision",
                    "tokenizer_path",
                    "hf_config_path",
                    "override_config",
                    "custom_chat_template",
                    "lora_adapter_path",
                    "lora_rank",
                    "lora",
                    "mtp",
                )
            },
            "template": config.data.get("apply_chat_template_kwargs"),
            "rollout": {
                k: rollout.get(k)
                for k in (
                    "name",
                    "dtype",
                    "seed",
                    "temperature",
                    "top_k",
                    "top_p",
                    "do_sample",
                    "ignore_eos",
                    "prompt_length",
                    "response_length",
                    "max_model_len",
                    "full_determinism",
                    "logprobs_mode",
                    "calculate_log_probs",
                    "enable_rollout_routing_replay",
                    "score_centering_topk",
                    "quantization",
                    "engine_kwargs",
                    "multi_turn",
                    "tensor_model_parallel_size",
                    "pipeline_model_parallel_size",
                    "expert_parallel_size",
                    "data_parallel_size",
                )
            },
        }
        for key in (
            "agent.agent_loop_config_path",
            "multi_turn.tool_config_path",
            "multi_turn.function_tool_path",
            "quantization_config_file",
        ):
            path = OmegaConf.select(rollout, key)
            if path:
                settings[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        directory = Path(root).expanduser().resolve() / "v1" / _digest(settings)
        logger.info("Initial rollout cache directory: %s", directory)
        return str(directory)
    except Exception:
        logger.warning("Cannot identify initial rollout settings, using online generation", exc_info=True)
        return None


class PromptCache:
    """One independent slot per sibling. Never reuse one response to fill a GRPO group."""

    def __init__(self, directory, config, io_limit):
        self.directory = directory
        self.config = config
        self.io_limit = io_limit
        self.hits = self.saved = 0

    @classmethod
    def create(cls, root, prompt, sampling_params, n, config, io_limit):
        # Only these text agents have a known set of inputs and external scoring.
        if prompt.get("agent_name") not in {"single_turn_agent", "codecontests_tool_agent"}:
            return None
        try:
            key = _digest(
                {
                    "messages": prompt["raw_prompt"],
                    "agent": prompt["agent_name"],
                    "tools": prompt.get("tools_kwargs"),
                    "selection": (prompt.get("extra_info") or {}).get("tool_selection"),
                    "sampling": sampling_params,
                    "n": int(n),
                }
            )
        except (TypeError, ValueError, KeyError):
            return None
        return cls(Path(root) / key[:2] / key, config, io_limit)

    def _eligible(self, output):
        if not isinstance(output, AgentLoopOutput) or output.reward_score is not None or output.multi_modal_data:
            return False
        extra = output.extra_fields
        if extra.get("min_global_steps") != 0 or extra.get("max_global_steps") != 0:
            return False
        length = len(output.response_ids)
        if not length or len(output.response_mask) != length:
            return False
        if self.config.calculate_log_probs and len(output.response_logprobs or []) != length:
            return False
        routes = output.routed_experts
        if self.config.enable_rollout_routing_replay and (routes is None or np.ndim(routes) != 3 or not len(routes)):
            return False
        return True

    def _read(self, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                payload = json.loads(data["metadata"].tobytes())
                if "routes" in data.files:
                    payload["routed_experts"] = data["routes"]
                output = AgentLoopOutput(metrics={}, **payload)
                if self._eligible(output):
                    return output
        except FileNotFoundError:
            pass
        except Exception:
            logger.warning("Invalid initial rollout cache %s, regenerating", path, exc_info=True)
        return None

    def _write(self, path, output):
        tmp = None
        try:
            # Cache before reward/teacher processing. Never pickle shared filesystem data.
            metadata = output.model_dump_json(exclude={"metrics", "routed_experts", "reward_score"}).encode()
            arrays = {"metadata": np.frombuffer(metadata, dtype=np.uint8)}
            if output.routed_experts is not None:
                arrays["routes"] = np.asarray(output.routed_experts, dtype=np.int16)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                np.savez(f, **arrays)
            os.replace(tmp, path)
            return True
        except Exception:
            logger.warning("Cannot save initial rollout cache %s", path, exc_info=True)
            return False
        finally:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)

    async def run(self, agent_loop, sampling_params, **kwargs):
        path = self.directory / f"{kwargs['session_id']}.npz"
        async with self.io_limit:
            output = await asyncio.to_thread(self._read, path)
        if output is not None:
            self.hits += 1
            return output

        output = await agent_loop.run(sampling_params, **kwargs)
        if self._eligible(output):
            async with self.io_limit:
                self.saved += int(await asyncio.to_thread(self._write, path, output))
        return output
