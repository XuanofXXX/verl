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
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

import examples.tmax.agent_loop as module
from examples.tmax.prepare_data import prepare
from examples.tmax.tasks import inspect_task, parse_reward
from verl.experimental.agent_loop.agent_loop import DictConfigWrap


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
        tokens = []
        for message in messages:
            tokens += [10] + [ord(c) for c in message["content"]] + [11]
        return tokens + ([12] if add_generation_prompt else [])

    def decode(self, tokens, **kwargs):
        return "".join(chr(t) for t in tokens)


ACTION = '<tool_call>{"name":"bash","arguments":{"command":"touch /tmp/done"}}</tool_call>'
XML_COMMAND = 'printf "%s\\n" "hello"\n' + r"grep '\d' /tmp/input"
XML_ACTION = (
    f"<tool_call>\n<function=bash>\n<parameter=command>\n{XML_COMMAND}\n</parameter>\n</function>\n</tool_call>"
)


class Environment:
    instances = []

    def __init__(self, *args, **kwargs):
        self.commands, self.closed, self.verified = [], False, False
        self.episode_timeout = 30
        self.paths = SimpleNamespace(trial_dir=self.trial_root / str(len(self.instances)))
        self.paths.trial_dir.mkdir()
        self.instances.append(self)

    async def start(self):
        pass

    async def execute(self, command, timeout_sec=None):
        self.commands.append(command)
        return {"stdout": "observation", "exit_code": 0}

    async def verify(self):
        self.verified = True
        return float(bool(self.commands))

    async def close(self):
        self.closed = True


class Server:
    def __init__(self, outputs, replay):
        self.outputs, self.replay, self.params = iter(outputs), replay, []

    async def generate(self, **kwargs):
        self.params.append(kwargs["sampling_params"])
        text = next(self.outputs)
        tokens = list(map(ord, text))
        routes = np.full((len(kwargs["prompt_ids"]) + len(tokens) - 1, 2, 2), 255, dtype=np.uint8)
        return SimpleNamespace(
            token_ids=tokens,
            log_probs=[-0.5] * len(tokens),
            extra_fields={},
            routed_experts=routes if self.replay else None,
        )


def make_agent(
    outputs=(ACTION, "done"), budget=4096, turns=32, replay=False, sandbox=None, tool_format="hermes", runtime=None
):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 4096,
                    "response_length": budget,
                    "enable_rollout_routing_replay": replay,
                    "multi_turn": {"format": tool_format},
                }
            }
        }
    )
    if runtime is not None:
        config = OmegaConf.merge(config, runtime)
    return module.TMaxAgentLoop(
        trainer_config=DictConfigWrap(config=config),
        server_manager=Server(outputs, replay),
        tokenizer=Tokenizer(),
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(config=OmegaConf.create({})),
        sandbox={} if sandbox is None else sandbox,
        max_turns=turns,
    )


async def run(agent):
    return await agent.run(
        {"logprobs": True},
        raw_prompt=[{"role": "user", "content": "solve"}],
        extra_info={"task_dir": "fake", "task_sha256": "fake"},
    )


def test_nested_hydra_sandbox_config_is_serializable_for_worker_protocol():
    config = OmegaConf.create(
        {
            "persistent_env": {"https_proxy": "http://proxy:8412"},
            "connection_env": {"E2B_DOMAIN": "sandbox.sankuai.com"},
        }
    )
    agent = make_agent(sandbox=config)
    assert json.loads(json.dumps(agent.sandbox_config)) == OmegaConf.to_container(config)


@pytest.mark.parametrize("custom_logs", [False, True])
def test_runtime_config_overrides_fixed_sandbox(tmp_path, custom_logs):
    fixed = OmegaConf.create({"log_dir": "/old/trials", "command_timeout": 60, "template_map": "pinned"})
    runtime = {
        "trainer": {"default_local_dir": str(tmp_path / "experiment/checkpoint")},
        "tmax": {
            "sandbox": {
                "log_dir": str(tmp_path / "custom logs") if custom_logs else str(tmp_path / "experiment"),
                "command_timeout": 180,
                "episode_timeout": 1200,
                "verifier_timeout_override": 600,
                "diagnostic_timeout": 30,
            }
        },
    }
    agent = make_agent(sandbox=fixed, runtime=runtime)
    expected = tmp_path / "custom logs" if custom_logs else tmp_path / "experiment"
    assert agent.sandbox_config["log_dir"] == str(expected)
    assert agent.sandbox_config["command_timeout"] == 180
    assert agent.sandbox_config["episode_timeout"] == 1200
    assert agent.sandbox_config["verifier_timeout_override"] == 600
    assert agent.sandbox_config["diagnostic_timeout"] == 30
    assert agent.sandbox_config["template_map"] == "pinned"
    assert fixed.log_dir == "/old/trials" and fixed.command_timeout == 60


@pytest.fixture(autouse=True)
def fake_sandbox(monkeypatch, tmp_path):
    Environment.instances = []
    Environment.trial_root = tmp_path
    monkeypatch.setattr(module, "HarborSandbox", Environment)


@pytest.mark.asyncio
async def test_me2b_only_dynamic_pool_accepts_unpinned_rows():
    agent = make_agent()
    agent.sandbox_backend = "me2b"
    with pytest.raises(ValueError, match="pinned template"):
        await run(agent)
    agent.sandbox_config["template_pool"] = {"capacity": 1}
    result = await run(agent)
    assert result.reward_score == 1
    assert Environment.instances[0].closed


@pytest.mark.asyncio
async def test_multiturn_reward_masks_and_routes():
    result = await run(make_agent(replay=True))
    assert result.reward_score == 1
    assert 0 in result.response_mask
    assert result.response_mask[-1] == 1
    assert sum(result.response_mask) == len(ACTION) + 4
    assert len(result.response_ids) == len(result.response_mask) == len(result.response_logprobs)
    assert all(p == 0 for p, m in zip(result.response_logprobs, result.response_mask, strict=True) if not m)
    assert len(result.routed_experts) == len(result.prompt_ids) + len(result.response_ids)
    assert result.routed_experts.dtype == np.int16
    assert (result.routed_experts[:-1] == 255).all()
    assert (result.routed_experts[-1] == -1).all()
    assert (result.as_dict()["routed_experts"][-1] == -1).all()
    assert result.as_dict()["rm_scores"][-1] == 1
    assert Environment.instances[0].closed and Environment.instances[0].verified


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("tool_format,action", [("hermes", ACTION), ("qwen3_coder", XML_ACTION)])
@pytest.mark.parametrize("episode_timeout", [False, True])
async def test_tmax_output_through_v1_transfer_queue(replay, tool_format, action, episode_timeout, monkeypatch):
    """Run V1's actual publishing method without initializing Ray/TransferQueue services."""
    import ast
    from unittest.mock import AsyncMock

    import torch

    path = Path(__file__).resolve().parents[3] / "verl/trainer/ppo/v1/agent_loop_tq.py"
    cls = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "AgentLoopWorkerTQ"
    )
    method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_agent_loop_postprocess")
    put = AsyncMock()
    from verl.trainer.ppo.metric_utils import compute_per_trajectory_moe_load_counts

    namespace = dict(
        torch=torch,
        compute_per_trajectory_moe_load_counts=compute_per_trajectory_moe_load_counts,
        AgentLoopOutput=module.AgentLoopOutput,
        tq=SimpleNamespace(async_kv_batch_put=put),
        list_of_dict_to_tensordict=lambda x: x,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    worker = SimpleNamespace(
        _rollout_num_experts=256,
        _compute_score=AsyncMock(),
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=lambda *a: None,
        _compute_position_ids=lambda ids, *a: torch.arange(ids.shape[-1]).unsqueeze(0),
    )
    agent = make_agent(replay=replay, outputs=(action, "done"), tool_format=tool_format)
    generate = agent.server_manager.generate

    async def generate_with_versions(**kwargs):
        turn = len(agent.server_manager.params)
        result = await generate(**kwargs)
        # Each turn may itself contain partial rollouts spanning versions.
        result.extra_fields.update(
            global_steps=2 if turn == 0 else 4,
            min_global_steps=0 if turn == 0 else 3,
            max_global_steps=2 if turn == 0 else 4,
        )
        return result

    agent.server_manager.generate = generate_with_versions
    if episode_timeout:

        async def start(self):
            self.episode_timeout = 0.1

        monkeypatch.setattr(Environment, "start", start)

        async def timeout_after_action(**kwargs):
            if agent.server_manager.params:
                await asyncio.Event().wait()
            return await generate_with_versions(**kwargs)

        agent.server_manager.generate = timeout_after_action
    output = await run(agent)
    expected_command = XML_COMMAND if tool_format == "qwen3_coder" else "touch /tmp/done"
    assert Environment.instances[0].commands == [expected_command]
    await namespace["_agent_loop_postprocess"](
        worker,
        output,
        False,
        uid="task",
        session_id=0,
        global_steps=1,
    )
    payload = put.await_args.kwargs
    field = payload["fields"][0]
    if replay:
        assert field["routed_experts"].dtype == torch.int16
        assert (field["routed_experts"][:-1] == 255).all()
        assert (field["routed_experts"][-1] == -1).all()
    assert payload["partition_id"] == "train"
    assert field["rm_scores"].sum().item() == 1
    if episode_timeout:
        assert field["loss_mask"].sum() == len(action)
        assert output.extra_fields["tmax_stop_reason"] == "episode_timeout"
    else:
        assert 0 in field["loss_mask"] and field["loss_mask"].sum() == len(action) + 4
    assert field["extra_fields"]["reward_extra_info"]["acc"] == 1
    expected_max = 2 if episode_timeout else 4
    assert output.extra_fields["global_steps"] == expected_max
    assert output.extra_fields["min_global_steps"] == 0
    assert output.extra_fields["max_global_steps"] == expected_max
    assert payload["tags"][0]["min_global_steps"] == 0
    assert payload["tags"][0]["max_global_steps"] == expected_max


@pytest.mark.asyncio
@pytest.mark.parametrize("budget,turns", [(4096, 1), (len(ACTION), 32), (len(ACTION) + 1, 32)])
async def test_last_action_executes_before_verification(budget, turns):
    result = await run(make_agent(budget=budget, turns=turns))
    assert result.reward_score == 1
    assert result.response_mask == [1] * len(ACTION)
    assert Environment.instances[0].commands == ["touch /tmp/done"]


@pytest.mark.asyncio
async def test_malformed_call_gets_feedback_without_execution():
    result = await run(make_agent(outputs=("<tool_call>{broken}</tool_call>", "done")))
    assert result.reward_score == 0
    assert not Environment.instances[0].commands
    assert 0 in result.response_mask


@pytest.mark.asyncio
async def test_parallel_trajectories_have_separate_sandboxes():
    results = await asyncio.gather(*(run(make_agent()) for _ in range(3)))
    assert len(Environment.instances) == 3
    assert all(e.closed and e.verified and len(e.commands) == 1 for e in Environment.instances)
    assert all(r.reward_score == 1 for r in results)


@pytest.mark.asyncio
async def test_concurrency_limit_shared_across_agent_instances(monkeypatch):
    active, peak = 0, 0

    async def start(self):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)

    async def close(self):
        nonlocal active
        active -= 1
        self.closed = True

    monkeypatch.setattr(Environment, "start", start)
    monkeypatch.setattr(Environment, "close", close)
    await asyncio.gather(*(run(make_agent()) for _ in range(10)))
    assert peak == 4 and active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["start", "execute", "verify"])
async def test_infrastructure_failure_aborts_and_deletes(monkeypatch, stage):
    async def fail(*args, **kwargs):
        raise RuntimeError("infrastructure failure")

    monkeypatch.setattr(Environment, stage, fail)
    with pytest.raises(RuntimeError, match="infrastructure"):
        await run(make_agent())
    assert Environment.instances[0].closed


@pytest.mark.asyncio
async def test_cancelled_generation_deletes_environment():
    agent = make_agent()
    started = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await asyncio.Event().wait()

    agent.server_manager.generate = generate
    task = asyncio.create_task(run(agent))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert Environment.instances[0].closed


@pytest.mark.parametrize(
    "reward", [None, {}, {"reward": "1"}, {"reward": True}, {"reward": float("nan")}, {"reward": 2}]
)
def test_invalid_verifier_reward_is_not_zero(reward):
    with pytest.raises(ValueError):
        parse_reward(reward)


def make_task(root, name):
    task = root / name
    (task / "tests").mkdir(parents=True)
    (task / "environment").mkdir()
    (task / "instruction.md").write_text(f"Solve {name}")
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "tests/test.sh").write_text("exit 0\n")
    return task


def test_preparation_qualification_split_and_hash(tmp_path):
    import pandas as pd

    tasks, output = tmp_path / "tasks", tmp_path / "data"
    reports = {}
    for name in ("a", "b", "c", "bad"):
        task = make_task(tasks, name)
        _, digest = inspect_task(task)
        reports[str(task)] = {"task_sha256": digest, "no_op": int(name == "bad"), "oracle": 1}
    report = tmp_path / "report.json"
    report.write_text(json.dumps(reports))
    prepare(tasks, output, report, valid_size=1)
    train, valid = (pd.read_parquet(output / f"{s}.parquet") for s in ("train", "valid"))
    assert len(train) == 2 and len(valid) == 1
    train_ids = {r["task_sha256"] for r in train.extra_info}
    assert train_ids.isdisjoint({r["task_sha256"] for r in valid.extra_info})
    (tasks / "a/tests/test.sh").write_text("exit 1\n")
    prepare(tasks, output, report, valid_size=1)
    assert len(pd.read_parquet(output / "train.parquet")) == 1


def test_symlink_assets_rejected(tmp_path):
    task = make_task(tmp_path, "task")
    (task / "escape").symlink_to("/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        inspect_task(task)


@pytest.mark.asyncio
async def test_real_docker(tmp_path):
    """Opt-in test using official Harbor and two fresh Docker containers."""
    import os

    if os.environ.get("TMAX_DOCKER_TEST") != "1":
        pytest.skip("Set TMAX_DOCKER_TEST=1 on a host with Harbor and Docker Compose")
    from examples.tmax.qualify import check

    task = Path(__file__).resolve().parents[3] / "examples/tmax/smoke_task"
    report = await check(task, tmp_path)
    assert "error" not in report, report
    assert report["no_op"] == 0 and report["oracle"] == 1


@pytest.mark.asyncio
async def test_bad_task_gets_qualification_error(tmp_path):
    from examples.tmax.qualify import check

    report = await check(tmp_path, tmp_path / "logs")
    assert report["no_op"] is None
    assert "Missing Harbor" in report["error"]


@pytest.mark.asyncio
async def test_sandbox_command_limits_and_audit_log(tmp_path):
    from examples.tmax.sandbox import HarborSandbox

    class Backend:
        async def exec(self, command, timeout_sec):
            self.command, self.timeout = command, timeout_sec
            return SimpleNamespace(return_code=7, stdout="abcdef", stderr="timed out")

    sandbox = HarborSandbox.__new__(HarborSandbox)
    sandbox.environment = Backend()
    sandbox.paths = SimpleNamespace(trial_dir=tmp_path)
    sandbox.command_timeout, sandbox.output_chars = 5, 3
    result = await sandbox.execute("printf '$HOME'; false")
    assert result["exit_code"] == 7
    assert result["stdout"] == "abc" and result["stderr"] == "tim"
    assert not result["timed_out"] and result["stdout_truncated"]
    assert sandbox.environment.command == "printf '$HOME'; false"
    assert sandbox.environment.timeout == 5
    assert json.loads((tmp_path / "commands.jsonl").read_text())["command"] == "printf '$HOME'; false"


@pytest.mark.asyncio
async def test_verification_has_its_own_deadline(monkeypatch):
    async def start(self):
        self.episode_timeout = 0.05

    async def verify(self):
        await asyncio.sleep(0.1)
        self.verified = True
        return 1.0

    monkeypatch.setattr(Environment, "start", start)
    monkeypatch.setattr(Environment, "verify", verify)
    result = await run(make_agent(turns=1))
    assert result.reward_score == 1
    assert Environment.instances[0].closed


@pytest.mark.asyncio
async def test_generation_timeout_without_completed_response_is_not_zero_reward(monkeypatch):
    async def start(self):
        self.episode_timeout = 0.02

    monkeypatch.setattr(Environment, "start", start)
    agent = make_agent()

    async def generate(**kwargs):
        await asyncio.Event().wait()

    agent.server_manager.generate = generate
    with pytest.raises(TimeoutError, match="before any model response"):
        await run(agent)
    assert not Environment.instances[0].verified
    assert Environment.instances[0].closed


@pytest.mark.asyncio
async def test_server_timeout_is_not_treated_as_episode_timeout():
    agent = make_agent()

    async def generate(**kwargs):
        raise TimeoutError("server transport failure")

    agent.server_manager.generate = generate
    with pytest.raises(TimeoutError, match="server transport"):
        await run(agent)
    assert not Environment.instances[0].verified


@pytest.mark.asyncio
async def test_routing_misalignment_is_not_silently_accepted():
    agent = make_agent(replay=True)
    original = agent.server_manager.generate

    async def generate(**kwargs):
        result = await original(**kwargs)
        result.routed_experts = result.routed_experts[:1]
        return result

    agent.server_manager.generate = generate
    with pytest.raises(RuntimeError, match="routing capture"):
        await run(agent)
    assert Environment.instances[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["tmax", "terminal_bench_2"])
async def test_terminal_verifier_limits_and_failure_metrics(tmp_path, monkeypatch, source):
    from examples.tmax.validation import terminal_metrics

    agent = make_agent(sandbox={"log_dir": str(tmp_path), "verifier_timeout_override": 120, "verifier_timeout": 600})
    options = {}

    def create(*args, **kwargs):
        options.update(kwargs)
        return Environment()

    async def timeout(self):
        raise TimeoutError

    agent.sandbox_class = create
    monkeypatch.setattr(Environment, "verify", timeout)
    kwargs = dict(data_source=source, global_steps=40, uid="current", session_id=1)
    with pytest.raises(TimeoutError):
        await agent.run(
            {"logprobs": True},
            raw_prompt=[{"role": "user", "content": "solve"}],
            extra_info={"task_dir": "fake", "task_sha256": "fake"},
            **kwargs,
        )
    if source == "tmax":
        assert options["verifier_timeout_override"] == 120
        assert not (tmp_path / "timeouts").exists()
        return
    assert "verifier_timeout_override" not in options and options["verifier_timeout"] is None
    agent._record_timeout(kwargs, "episode")
    agent._record_timeout(dict(kwargs, uid="previous"), "episode")
    rates = terminal_metrics(tmp_path, 40, {(source, "current"): 2}, [source], {"acc": [0.0]})
    names = ("episode_timeout", "verifier_timeout", "valid_return")
    assert rates == {f"val-aux/{source}/{key}_rate": 0.5 for key in names}
