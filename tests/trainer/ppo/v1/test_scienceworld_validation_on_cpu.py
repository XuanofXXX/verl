# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run ScienceWorld through V1's agent dispatcher, queue writer, and validation logger."""

import ast
import json
import uuid
from collections import defaultdict
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import verl.experimental.agent_loop.agent_loop as loops
import verl.trainer.ppo.v1.agent_loop_tq as worker_module
from verl.trainer.ppo.metric_utils import process_validation_metrics
from verl.utils import tensordict_utils as tu


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
        return [ord(c) for message in messages for c in message["content"]] + [1]

    def decode(self, tokens, **kwargs):
        return "".join(chr(t) for t in tokens)


@pytest.mark.asyncio
async def test_v1_dispatch_and_queue_keep_scienceworld_partial_credit(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    configs = OmegaConf.load(root / "examples/alfworld/agent_loop.yaml")
    scienceworld = next(config for config in configs if config.name == "scienceworld")
    scienceworld.max_steps = 1
    monkeypatch.setitem(loops._agent_loop_registry, "scienceworld", scienceworld)
    closed = []

    async def handle(request):
        op = request.url.path[1:]
        body = json.loads(request.content)
        if op == "create":
            return httpx.Response(200, json={"id": 9})
        assert body["id"] == 9
        if op == "reset":
            return httpx.Response(
                200,
                json={
                    "task_name": "boil",
                    "var_num": 3,
                    "task_description": "Boil water.",
                    "observation": "You see a stove.",
                    "score": 0,
                    "done": False,
                },
            )
        if op == "close":
            closed.append(body["id"])
            return httpx.Response(200, json=True)
        return httpx.Response(200, json={"observation": "Heating.", "score": 40, "done": False})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_class(transport=httpx.MockTransport(handle), **kw))
    cls = worker_module.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 4096,
                    "response_length": 2048,
                }
            },
            "data": {},
        }
    )
    worker.tokenizer = Tokenizer()
    worker.processor = worker.dataset_cls = worker.hf_model_type = None
    worker.tools = []
    worker.llm_client = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                token_ids=[ord(c) for c in "look around"],
                log_probs=None,
                extra_fields={},
            )
        )
    )
    worker.reward_loop_worker_handles = []
    worker.distillation_enabled = False
    worker._compute_multi_modal_inputs = lambda *args: None
    worker._compute_position_ids = lambda ids, *args: torch.zeros_like(ids)
    put = AsyncMock()
    monkeypatch.setattr(worker_module.tq, "async_kv_batch_put", put)
    await worker._run_agent_loop(
        {},
        trajectory={"step": 15, "sample_index": 0, "rollout_n": 0, "validate": True},
        trace=False,
        agent_name="scienceworld",
        uid="scienceworld-3",
        session_id=0,
        global_steps=15,
        data_source="scienceworld/agent_eval",
        reward_model={"ground_truth": ""},
        extra_info={
            "scienceworld_server": "http://simulator",
            "scienceworld_task_id": 3,
            "scienceworld_task_name": "boil",
            "scienceworld_variation": 3,
        },
    )
    queued = put.call_args.kwargs
    assert queued["partition_id"] == "val"
    assert queued["fields"]["rm_scores"].sum().item() == pytest.approx(0.4)
    row = queued["fields"][0]
    assert row["data_source"] == "scienceworld/agent_eval"
    assert row["extra_fields"]["reward_extra_info"]["acc"] == 0
    assert row["extra_fields"]["reward_extra_info"]["scienceworld_score"] == 40
    assert closed == [9]


def test_v1_logs_alfworld_and_scienceworld_metrics_separately():
    # Execute the actual V1 logging method without constructing a trainer or Ray cluster.
    path = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_val_metrics_update")
    namespace = {"np": np, "process_validation_metrics": process_validation_metrics}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer": {"validation_pass_at_ks": [1], "validation_data_dir": "/unused"}})
    )
    sources = ["alfworld/valid_unseen", "scienceworld/agent_eval", "scienceworld/agent_eval"]
    uids = ["alf-1", "sci-1", "sci-2"]
    metrics = namespace["_val_metrics_update"](
        trainer,
        sources,
        uids,
        {"acc": [1, 0, 1], "reward": [1, 0.4, 1], "scienceworld_score": [None, 40, 100]},
        [4, 2, 6],
        expected_acc_counts={(source, uid): 1 for source, uid in zip(sources, uids, strict=True)},
    )
    assert metrics["val-core/alfworld/valid_unseen/acc/mean@1"] == 1
    assert metrics["val-core/scienceworld/agent_eval/acc/mean@1"] == 0.5
    assert metrics["val-aux/scienceworld/agent_eval/reward/mean@1"] == 0.7
    assert metrics["val-aux/scienceworld/agent_eval/scienceworld_score/mean@1"] == 70


@pytest.mark.parametrize("scienceworld_first", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_v1_validate_fetches_mixed_environment_fields_and_logs_them(scienceworld_first, overlap):
    path = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer"
    )
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_validate", "_submit_validation_batches", "_collect_validation", "_val_metrics_update")
    ]
    namespace = {
        "np": np,
        "uuid": uuid,
        "defaultdict": defaultdict,
        "tu": tu,
        "process_validation_metrics": process_validation_metrics,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    queued = {}
    submitted = []
    sources = ["alfworld/valid_unseen", "scienceworld/agent_eval"]
    if scienceworld_first:
        sources.reverse()

    def generate(batch):
        assert batch["validate"] is True and batch["global_steps"] == 15
        source, uid = batch["data_source"][0], batch["uid"][0]
        scienceworld = source.startswith("scienceworld/")
        extra = {"acc": 0 if scienceworld else 1, "steps": 2}
        if scienceworld:
            extra["scienceworld_score"] = 40
        queued[f"{uid}_0_0"] = {
            "uid": np.array([uid]),
            "num_turns": np.array([2]),
            "rm_scores": torch.tensor([[0.4 if scienceworld else 1.0]], dtype=torch.float64),
            "data_source": np.array([source]),
            "reward_model": np.array([{"ground_truth": ""}], dtype=object),
            "extra_fields": np.array([{"reward_extra_info": extra}], dtype=object),
        }
        submitted.append(
            SimpleNamespace(
                keys=[f"{uid}_0_0"], partition_id="val", tags=[{"min_global_steps": 15, "max_global_steps": 15}]
            )
        )

    def sample(**kwargs):
        assert kwargs == {"global_steps": 15, "partition_id": "val", "batch_size": 1}
        return submitted.pop(), None  # Overlapped groups can finish out of order.

    def fetch(*, keys, partition_id, select_fields):
        assert partition_id == "val" and keys[0] in queued
        if select_fields == ["prompts", "responses"]:
            return {name: torch.nested.nested_tensor([torch.tensor([65])]) for name in select_fields}
        assert {"data_source", "rm_scores", "extra_fields"} <= set(select_fields)
        return {name: queued[keys[0]][name] for name in select_fields}

    namespace["tq"] = SimpleNamespace(kv_batch_put=Mock(), kv_batch_get=fetch)
    namespace["kv_clear_storage_first"] = Mock()
    trainer = SimpleNamespace(
        config=OmegaConf.create(
            {
                "trainer": {"validation_pass_at_ks": [1], "validation_data_dir": "/unused"},
                "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
            }
        ),
        val_dataloader=[
            {
                "raw_prompt": np.array([[{"role": "user", "content": "task"}]], dtype=object),
                "data_source": np.array([source], dtype=object),
            }
            for source in sources
        ],
        global_steps=15,
        agent_loop_manager=SimpleNamespace(generate_sequences=generate),
        replay_buffer=SimpleNamespace(sample=sample),
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=[]),
        tokenizer=SimpleNamespace(pad_token_id=0, decode=lambda *args, **kwargs: "text"),
        _maybe_log_val_generations=Mock(),
        _dump_generations=Mock(),
    )
    for name in ("_submit_validation_batches", "_collect_validation", "_val_metrics_update"):
        setattr(trainer, name, MethodType(namespace[name], trainer))
    if overlap:
        expected = {}
        sizes = list(trainer._submit_validation_batches(15, expected, low_priority=True))
        trainer.global_steps = 16
        metrics = trainer._collect_validation(15, sizes, expected)
    else:
        metrics = namespace["_validate"](trainer)
    assert trainer._dump_generations.call_args.kwargs["step"] == 15
    assert trainer._maybe_log_val_generations.call_args.kwargs["step"] == 15
    assert metrics["val-core/alfworld/valid_unseen/acc/mean@1"] == 1
    assert metrics["val-core/scienceworld/agent_eval/acc/mean@1"] == 0
    assert metrics["val-aux/scienceworld/agent_eval/reward/mean@1"] == 0.4
    assert metrics["val-aux/scienceworld/agent_eval/scienceworld_score/mean@1"] == 40
    assert not any("alfworld" in key and "scienceworld_score" in key for key in metrics)
    assert namespace["kv_clear_storage_first"].call_count == 2
    assert all(call.kwargs["partition_id"] == "val" for call in namespace["tq"].kv_batch_put.call_args_list)
    assert sorted(trainer._maybe_log_val_generations.call_args.kwargs["scores"]) == [0.4, 1]
