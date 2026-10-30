"""Exercise V1 rollout field fetching, sorting, and JSONL persistence."""

import ast
import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_v1_rollout_saves_reward_diagnostics(tmp_path):
    path = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PPOTrainer")
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_log_rollout_data", "_write_generations")
    ]
    for method in methods:
        method.decorator_list = []

    class Tokens(list):
        def to_padded_tensor(self, **kwargs):
            return self

    class Scores:
        def sum(self, **kwargs):
            return np.array([0.0, 1.0])

    data = dict(
        uid=np.array(["b", "a"]),
        prompts=Tokens([[1], [2]]),
        responses=Tokens([[3], [4]]),
        rm_scores=Scores(),
        reward_model=np.array([{"ground_truth": "B"}, {"ground_truth": "A"}]),
        extra_fields=np.array(
            [
                {
                    "reward_extra_info": {
                        "failure_reason": "wrong_answer",
                        "first_failure": json.dumps({"index": 0, "stdout": "bad"}),
                    }
                },
                {},
            ]
        ),
    )

    def fetch(**kwargs):
        assert "extra_fields" in kwargs["select_fields"]
        return data

    ns = dict(
        os=os,
        json=json,
        np=np,
        KVBatchMeta=object,
        tq=SimpleNamespace(kv_batch_get=fetch),
        marked_timer=lambda *a, **kw: nullcontext(),
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), ns)
    trainer = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: str(ids)))
    trainer._dump_generations = lambda **kw: ns["_write_generations"](**kw, global_steps=13)
    ns["_log_rollout_data"](trainer, SimpleNamespace(keys=["b_0_0", "a_0_0"], partition_id=0), {}, str(tmp_path))
    rows = [json.loads(line) for line in (tmp_path / "13.jsonl").read_text().splitlines()]
    assert rows[0]["uid"] == "a_0_0" and rows[0]["failure_reason"] is None
    assert rows[1]["uid"] == "b_0_0" and rows[1]["failure_reason"] == "wrong_answer"
    assert json.loads(rows[1]["first_failure"])["stdout"] == "bad"
