import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from verl.trainer.ppo.utils import create_rl_dataset
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.tensordict_utils import get_tensordict


def test_mixed_batch_preserves_agent_reward_inputs_and_repeat_order(tmp_path):
    config = OmegaConf.create(
        {
            "custom_cls": {"path": "pkg://examples.mixed_grpo.dataset", "name": "MixedTaskDataset"},
            "filter_overlong_prompts": False,
        }
    )
    paths = []
    for source, agent, info in [
        ("math_dapo", None, {"index": "math-uuid"}),
        ("tmax", "tmax", {"index": 1, "template": "pinned"}),
        ("codecontests", None, {"index": 2, "requires_checker": True}),
        ("alfworld/train", "alfworld", {"index": 3, "game_file": "game.tw-pddl"}),
    ]:
        row = {
            "prompt": [{"role": "user", "content": "task"}],
            "data_source": source,
            "extra_info": info,
            "reward_model": {"style": "rule", "ground_truth": source},
        }
        if agent:
            row["agent_name"] = agent
        if source == "math_dapo":
            row["__index_level_0__"] = 0
        path = tmp_path / f"{len(paths)}.parquet"
        pq.write_table(pa.Table.from_pylist([row]), path)
        paths.append(str(path))

    dataset = create_rl_dataset(paths + [paths[1]], config, tokenizer=None, processor=None)
    batch = get_tensordict(collate_fn(list(dataset)))
    assert list(batch["agent_name"]) == ["single_turn_agent", "tmax", "single_turn_agent", "alfworld", "tmax"]
    assert list(batch["index"]) == list(range(5))
    assert "__index_level_0__" not in batch
    assert [r["ground_truth"] for r in batch["reward_model"]] == list(batch["data_source"])
    assert batch["extra_info"][0]["index"] == "math-uuid"
    assert batch["extra_info"][2]["requires_checker"]
    assert batch["extra_info"][3]["game_file"] == "game.tw-pddl"
    assert batch["extra_info"][4]["template"] == "pinned"
