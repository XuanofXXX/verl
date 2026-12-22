"""Run environment qualification or a real vLLM completion through the training AgentLoop."""

import argparse
import ast
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from examples.efe.agent_loop import EFEAgentLoop, RemoteEFESandbox
from verl.experimental.agent_loop.agent_loop import DictConfigWrap


async def qualify(manifest, output):
    row, config = manifest["row"], manifest["sandbox"]
    report = {}
    for mode in ("no_op", "zero_actions", "oracle"):
        env = RemoteEFESandbox(
            row["extra_info"]["task_dir"],
            row["extra_info"]["task_sha256"],
            expected_template=row["extra_info"]["template"],
            **config,
        )
        try:
            await env.start()
            if mode != "no_op":
                actions = np.zeros((10, 4))
                if mode == "oracle":
                    with np.load(
                        Path(row["extra_info"]["task_dir"]) / "solution/oracle.npz", allow_pickle=False
                    ) as data:
                        actions = data["actions"]
                # Qualification only: the model trial uses a separate fresh sandbox.
                command = "python - <<'PY'\nimport mw_tool\ns=mw_tool.Session()\n"
                command += f"a={actions.tolist()!r}\nprint(s.replay(a))\ns.save_trajectory()\ns.close()\nPY"
                result = await env.execute(command)
                if result["exit_code"]:
                    raise RuntimeError(result)
            report[mode] = {"reward": await env.verify(), "trial_dir": str(env.paths.trial_dir)}
            if mode != "no_op":
                generated = ast.literal_eval(result["stdout"])
                replayed = json.loads((env.paths.trial_dir / "replay-0.json").read_text())
                if generated["state_sha"] != replayed["state_sha"]:
                    raise RuntimeError("Agent and verifier replay states differ")
                report[mode].update(replay_state_sha_equal=True, n_actions=replayed["control_steps"])
        finally:
            await env.close()
        (output / "qualification.json").write_text(json.dumps(report, indent=2))
        print(mode, report[mode], flush=True)
    if [report[m]["reward"] for m in ("no_op", "zero_actions", "oracle")] != [0, 0, 1]:
        raise RuntimeError("EFE environment qualification failed")


class CompletionServer:
    """Smoke-only HTTP bridge. Training uses verl's normal server manager."""

    def __init__(self, client, base_url, model, eos_token_id):
        self.client, self.url, self.model = client, base_url.rstrip("/") + "/completions", model
        self.eos_token_id = eos_token_id

    async def generate(self, request_id, prompt_ids, sampling_params, priority=0):
        response = await self.client.post(
            self.url,
            json={
                "model": self.model,
                "prompt": prompt_ids,
                "max_tokens": sampling_params["max_tokens"],
                "temperature": sampling_params.get("temperature", 0),
                "seed": sampling_params.get("seed", 42),
                "logprobs": 1,
                "return_token_ids": True,
                "skip_special_tokens": False,
                "stop_token_ids": [self.eos_token_id],
            },
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        return SimpleNamespace(
            token_ids=choice["token_ids"],
            log_probs=choice["logprobs"]["token_logprobs"],
            routed_experts=None,
            extra_fields={},
        )


async def rollout(manifest, output, args):
    import httpx
    from transformers import AutoConfig, AutoTokenizer

    row = manifest["row"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_type = AutoConfig.from_pretrained(args.model_path, local_files_only=True).model_type
    config = OmegaConf.create(
        dict(
            trainer=dict(use_v1=True),
            actor_rollout_ref=dict(
                rollout=dict(
                    prompt_length=8192,
                    response_length=16384,
                    multi_turn=dict(format="qwen3_coder"),
                )
            ),
        )
    )
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        server = CompletionServer(client, args.base_url, args.model, tokenizer.eos_token_id)
        agent = EFEAgentLoop(
            trainer_config=DictConfigWrap(config=config),
            server_manager=server,
            tokenizer=tokenizer,
            processor=None,
            dataset_cls=None,
            hf_model_type=model_type,
            data_config=DictConfigWrap(
                config=OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})
            ),
            sandbox=manifest["sandbox"],
            max_turns=16,
            max_concurrent=1,
        )
        started = time.monotonic()
        result = await agent.run(
            {"temperature": 0, "logprobs": True, "max_tokens": 4096},
            raw_prompt=row["prompt"],
            extra_info=row["extra_info"],
            uid="efe-smoke",
        )
    training = result.as_dict()
    assert len(result.response_ids) == len(result.response_mask) == len(result.response_logprobs)
    assert training["rm_scores"].sum().item() == result.reward_score
    summary = dict(
        reward=result.reward_score,
        wall_seconds=round(time.monotonic() - started, 2),
        prompt_tokens=len(result.prompt_ids),
        response_tokens=len(result.response_ids),
        assistant_tokens=sum(result.response_mask),
        tool_context_tokens=result.response_mask.count(0),
        logprob_count=len(result.response_logprobs),
        **result.extra_fields,
    )
    (output / "model_rollout.json").write_text(json.dumps(summary, indent=2))
    (output / "agent_output.json").write_text(result.model_dump_json(indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["qualify", "rollout"])
    parser.add_argument("--manifest", type=Path, default=Path("output/efe/prepared/manifest.json"))
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen35-35b-a3b")
    parser.add_argument("--model-path")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.mode == "qualify":
        asyncio.run(qualify(manifest, args.manifest.parent))
    else:
        if not args.model_path:
            parser.error("rollout requires --model-path pointing to the local tokenizer/config")
        asyncio.run(rollout(manifest, args.manifest.parent, args))
