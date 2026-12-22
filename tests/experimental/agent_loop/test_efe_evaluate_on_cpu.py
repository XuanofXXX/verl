"""Batch evaluation must preserve failures, coverage, settings and cancellation."""

import asyncio
import json

import pytest

from examples.efe.evaluate import bind_run, run_trials, select_tasks, summarize


def rows(*names):
    return [{"extra_info": {"task_dir": "/tasks/" + name, "task_sha256": name + "-hash"}} for name in names]


def grade(reward):
    return dict(reward=reward, assistant_tokens=10, tool_context_tokens=4)


def test_full_suite_does_not_silently_become_one_downloaded_task(tmp_path):
    task = tmp_path / "tasks/metaworldplus/metaworldplus-reach-i00-privileged"
    task.mkdir(parents=True)
    (task / "task.toml").touch()
    with pytest.raises(ValueError, match="all 50"):
        select_tasks(tmp_path, None)
    assert select_tasks(tmp_path, ["reach", "reach"]) == [task]
    with pytest.raises(ValueError, match="Invalid"):
        select_tasks(tmp_path, ["metaworldplus-reach-i00-standard"])


def test_resume_requires_identical_settings_and_assets(tmp_path):
    bind_run(tmp_path, {"model": "a", "task_sha256": "hash1"}, False)
    bind_run(tmp_path, {"model": "a", "task_sha256": "hash1"}, True)
    with pytest.raises(ValueError, match="already contains"):
        bind_run(tmp_path, {"model": "a", "task_sha256": "hash1"}, False)
    with pytest.raises(ValueError, match="changed"):
        bind_run(tmp_path, {"model": "a", "task_sha256": "hash2"}, True)


def test_incomplete_evaluation_cannot_publish_full_success_rate():
    summary = summarize(
        [
            dict(status="graded", wall_seconds=3, **grade(1)),
            dict(status="error", detail="connection error"),
        ],
        3,
    )
    assert summary["success_rate"] is None
    assert summary["success_rate_graded"] == 1
    assert summary["errors"] == 1 and summary["pending"] == 1
    assert summary["coverage"] == 1 / 3


@pytest.mark.asyncio
async def test_resume_keeps_zero_rewards_and_retries_only_errors(tmp_path):
    called = []

    async def first(row, attempt):
        name = row["extra_info"]["task_dir"].split("/")[-1]
        called.append(name)
        if name == "error":
            raise RuntimeError("test infrastructure failure")
        return grade(0 if name == "zero" else 1)

    tasks = rows("zero", "one", "error")
    await run_trials(tasks, tmp_path, 2, first)
    assert set(called) == {"zero", "one", "error"}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["task_failures"] == 1 and summary["errors"] == 1
    assert summary["success_rate"] is None
    called.clear()
    await run_trials(tasks, tmp_path, 2, first)
    assert not called

    async def retry(row, attempt):
        called.append(row["extra_info"]["task_dir"])
        return grade(1)

    await run_trials(tasks, tmp_path, 2, retry, retry_errors=True)
    assert called == ["/tasks/error"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["success_rate"] == 2 / 3
    assert len(list((tmp_path / "error/attempts").glob("*/result.json"))) == 2
    assert len(list((tmp_path / "zero/attempts").glob("*/result.json"))) == 1


@pytest.mark.asyncio
async def test_concurrency_and_cancellation_wait_for_cleanup(tmp_path):
    active, peak, cleaned = 0, 0, 0
    ready = asyncio.Event()

    async def hanging(row, attempt):
        nonlocal active, peak, cleaned
        active += 1
        peak = max(peak, active)
        if active == 2:
            ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.01)
            active -= 1
            cleaned += 1

    batch = asyncio.create_task(run_trials(rows("a", "b", "c", "d"), tmp_path, 2, hanging))
    await asyncio.wait_for(ready.wait(), 2)
    batch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await batch
    assert peak == cleaned == 2 and active == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["errors"] == 2 and summary["pending"] == 2


@pytest.mark.asyncio
async def test_unfinished_sandbox_blocks_new_attempt(tmp_path):
    path = tmp_path / "task/attempts/old/trials/trial/environment.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"agent_id": "still-active", "agent_deleted": False}))
    called = False

    async def run(row, attempt):
        nonlocal called
        called = True
        return grade(1)

    with pytest.raises(RuntimeError, match="cleanup incomplete"):
        await run_trials(rows("task"), tmp_path, 1, run)
    assert not called


@pytest.mark.asyncio
async def test_vllm_completion_contract_preserves_tokens_logprobs_and_sampling_seed():
    import httpx

    from examples.efe.smoke import CompletionServer

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/completions"
        assert body["prompt"] == [10, 20]
        assert body["seed"] == 17 and body["max_tokens"] == 3
        assert body["return_token_ids"] and not body["skip_special_tokens"]
        assert body["stop_token_ids"] == [99]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "token_ids": [31, 99],
                        "logprobs": {"token_logprobs": [-0.4, -0.5]},
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        server = CompletionServer(client, "http://vllm.test/v1", "local-model", 99)
        output = await server.generate("request", [10, 20], {"max_tokens": 3, "seed": 17})
    assert output.token_ids == [31, 99] and output.log_probs == [-0.4, -0.5]
