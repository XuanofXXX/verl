"""Diagnostic only: real host vLLM -> mini -> disposable me2b sandbox."""

import argparse
import asyncio
import json
from pathlib import Path

from harbor.models.agent.context import AgentContext
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from harbor_me2b import Me2BEnvironment
from harbor_me2b.mini_swe_agent import HostMiniSweAgent


async def smoke(output, api_base, model):
    output.mkdir(parents=True, exist_ok=False)
    definition = output / "environment"
    definition.mkdir()
    context = AgentContext()
    environment = Me2BEnvironment(
        environment_dir=definition,
        environment_name="mini-host-smoke",
        session_id="mini-host-smoke",
        trial_paths=TrialPaths(trial_dir=output),
        task_env_config=EnvironmentConfig(workdir="/tmp"),
        template="ubuntu_24",
        sandbox_timeout=300,
    )
    agent = HostMiniSweAgent(
        logs_dir=output / "agent",
        model_name=model,
        api_base=api_base,
        step_limit=5,
        max_tokens=1024,
        model_timeout=90,
    )
    report = {"diagnostic_only": True, "benchmark_score": None}
    try:
        async with asyncio.timeout(240):
            await environment.start(force_build=False)
            await agent.setup(environment)
            await agent.run(
                "Create /tmp/mini-host-smoke.txt containing exactly mini-host-ok followed by a newline. "
                "Read the file to verify it, then submit. Do not install or download anything.",
                environment,
                context,
            )
            check = await environment.exec("cat /tmp/mini-host-smoke.txt", timeout_sec=10)
            report.update(file_content=check.stdout, return_code=check.return_code)
            assert check.return_code == 0 and check.stdout == "mini-host-ok\n", report
            assert context.metadata["mini_exit_status"] == "Submitted", context
            report["passed"] = True
    except BaseException as exc:
        report.update(passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            await environment.stop(delete=True)
            report["sandbox_stopped"] = True
        finally:
            report["context"] = context.model_dump()
            (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="openai/qwen35-35b-a3b")
    args = parser.parse_args()
    asyncio.run(smoke(args.output.resolve(), args.api_base, args.model))


if __name__ == "__main__":
    main()
