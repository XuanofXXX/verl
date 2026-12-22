"""EFE isolation and the actual V1 publishing path, without live services."""

import ast
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from omegaconf import OmegaConf

import examples.efe.agent_loop as module
from examples.efe.tasks import inspect_task
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, DictConfigWrap


def load_method(path, class_name, method_name, namespace):
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == method_name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method_name]


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [0.0, 1.0])
async def test_efe_output_through_v1(score, monkeypatch, tmp_path):
    action = '<tool_call>{"name":"bash","arguments":{"command":"python /app/output/gen.py"}}</tool_call>'

    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
            tokens = []
            for message in messages:
                tokens += [10] + [ord(c) for c in message["content"]] + [11]
            return tokens + ([12] if add_generation_prompt else [])

        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    class Environment:
        def __init__(self, *args, **kwargs):
            assert kwargs["expected_template"] == "pinned"
            assert kwargs["command_timeout"] == 17
            self.paths, self.episode_timeout = SimpleNamespace(trial_dir=tmp_path), 60
            self.start, self.execute, self.verify, self.close = (
                AsyncMock(),
                AsyncMock(return_value={"stdout": "observed"}),
                AsyncMock(return_value=score),
                AsyncMock(),
            )
            instances.append(self)

    instances, responses = [], iter([action, "done"])

    async def generate(**kwargs):
        ids = list(map(ord, next(responses)))
        return SimpleNamespace(token_ids=ids, log_probs=[-0.25] * len(ids), routed_experts=None, extra_fields={})

    monkeypatch.setattr(module, "RemoteEFESandbox", Environment)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"prompt_length": 4096, "response_length": 4096, "multi_turn": {"format": "hermes"}}
            },
            "efe": {"sandbox": {"command_timeout": 17}},
        }
    )
    agent = module.EFEAgentLoop(
        trainer_config=DictConfigWrap(config=config),
        server_manager=SimpleNamespace(generate=generate),
        tokenizer=Tokenizer(),
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(config=OmegaConf.create({})),
        sandbox={},
    )
    output = await agent.run(
        {"logprobs": True},
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={"task_dir": "task", "task_sha256": "hash", "template": "pinned"},
    )
    root = Path(__file__).resolve().parents[3]
    put = AsyncMock()
    ns = dict(
        torch=torch,
        AgentLoopOutput=AgentLoopOutput,
        tq=SimpleNamespace(async_kv_batch_put=put),
        list_of_dict_to_tensordict=lambda fields: fields,
    )
    postprocess = load_method(
        root / "verl/trainer/ppo/v1/agent_loop_tq.py", "AgentLoopWorkerTQ", "_agent_loop_postprocess", ns
    )
    compute = load_method(root / "verl/experimental/agent_loop/agent_loop.py", "AgentLoopWorker", "_compute_score", ns)
    worker = SimpleNamespace(
        reward_loop_worker_handles=None,
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=lambda *a: None,
        _compute_position_ids=lambda ids, *a: torch.arange(ids.shape[-1]).unsqueeze(0),
    )
    worker._compute_score = lambda outputs, kwargs: compute(worker, outputs, kwargs)
    await postprocess(worker, output, False, uid="efe", session_id=0, global_steps=0)
    payload = put.await_args.kwargs
    field = payload["fields"][0]
    assert payload["partition_id"] == "train"
    assert field["rm_scores"].sum().item() == score
    assert 0 in field["loss_mask"] and field["loss_mask"].sum().item() == len(action) + 4
    assert all(p == 0 for p, m in zip(output.response_logprobs, output.response_mask, strict=True) if not m)
    assert field["extra_fields"]["efe_trial_dir"] == str(tmp_path)
    assert field["extra_fields"]["official_environment"] is False
    instances[0].verify.assert_awaited_once()
    instances[0].close.assert_awaited_once()


def test_shared_tooling_is_part_of_task_hash(tmp_path):
    task = tmp_path / "metaworldplus-reach-i00-privileged"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text('[metadata]\ntask_type="trajectory"\n[verifier]\nenvironment_mode="separate"\n')
    (task / "instruction.md").write_text("Reach")
    for subdir in ("environment", "tests"):
        (task / subdir / "instance.npz").write_bytes(b"frozen")
    shared = tmp_path / "embodied_first_exam/benchmarks/metaworldplus/privileged"
    for filename in ("environment/mw_tool.py", "tests/grade.py"):
        path = shared / filename
        path.parent.mkdir(parents=True)
        path.write_text("pass")
    before = inspect_task(task, tmp_path)[1]
    (shared / "tests/grade.py").write_text("changed")
    assert inspect_task(task, tmp_path)[1] != before
    (task / "tests/instance.npz").write_bytes(b"different")
    with pytest.raises(ValueError, match="instances differ"):
        inspect_task(task, tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("grader_error", [0, 1])
async def test_replay_uses_separate_sandbox_and_propagates_grader_errors(monkeypatch, tmp_path, grader_error):
    # SDK lives in the isolated interpreter; fake only that boundary for this unit test.
    monkeypatch.setitem(sys.modules, "me2b", SimpleNamespace(AsyncSandbox=object, CommandExitException=RuntimeError))
    sandbox_module = importlib.import_module("examples.efe.sandbox")
    sandbox = sandbox_module.EFESandbox.__new__(sandbox_module.EFESandbox)
    agent_files = SimpleNamespace(
        exists=AsyncMock(return_value=True),
        get_info=AsyncMock(return_value=SimpleNamespace(size=4, symlink_target=None)),
        read=AsyncMock(return_value=b"npz!"),
    )
    reward = json.dumps({"success": 1, "grader_error": grader_error}).encode()
    verifier_files = SimpleNamespace(
        write=AsyncMock(),
        exists=AsyncMock(side_effect=lambda p, **kw: p.endswith("reward.json")),
        read=AsyncMock(return_value=reward),
    )
    sandbox.agent, sandbox.verifier = SimpleNamespace(files=agent_files), SimpleNamespace(files=verifier_files)
    sandbox.paths, sandbox.verifier_timeout = SimpleNamespace(trial_dir=tmp_path), 10
    grader = tmp_path / "grade.py"
    grader.write_text("trusted grader")
    sandbox.assets = {"grade": grader}
    sandbox.create = AsyncMock()
    sandbox.command = AsyncMock(return_value={"exit_code": 0})
    if grader_error:
        with pytest.raises(RuntimeError, match="grader failed"):
            await sandbox.verify()
    else:
        assert await sandbox.verify() == 1
    sandbox.create.assert_awaited_once_with("verifier")
    assert sandbox.command.await_args.args[0] is sandbox.verifier
    assert agent_files.read.await_args.args == ("/app/output/trajectory.npz",)
    assert verifier_files.write.await_args_list[0].args == ("/app/output/trajectory.npz", b"npz!")


@pytest.mark.asyncio
async def test_close_attempts_both_sandboxes_after_failure(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "me2b", SimpleNamespace(AsyncSandbox=object, CommandExitException=RuntimeError))
    cls = importlib.import_module("examples.efe.sandbox").EFESandbox
    sandbox = cls.__new__(cls)
    sandbox.agent = SimpleNamespace(kill=AsyncMock(side_effect=RuntimeError("unavailable")))
    sandbox.verifier = SimpleNamespace(kill=AsyncMock())
    verifier = sandbox.verifier
    sandbox.paths, sandbox.report, sandbox.cleanup_timeout = SimpleNamespace(trial_dir=tmp_path), {}, 5
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await sandbox.close()
    verifier.kill.assert_awaited_once()
    assert sandbox.report["verifier_deleted"]
