"""Mix the native math, CodeContests, ALFWorld and TMax parquet schemas."""

import numpy as np
from omegaconf import ListConfig
from torch.utils.data import ConcatDataset, Dataset, Subset

from verl.utils.dataset.rl_dataset import RLHFDataset


class MixedTaskDataset(Dataset):
    # AgentLoopWorker uses the dataset class to process the prompt's media.
    process_multi_modal_info = RLHFDataset.process_multi_modal_info

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        if not isinstance(data_files, (list, ListConfig)):
            data_files = [data_files]
        # Concatenate row indices, not Arrow tables. In particular, math uses
        # UUIDs while the other datasets use integers for extra_info.index.
        unique_shards = {path: RLHFDataset(path, tokenizer, config, processor) for path in dict.fromkeys(data_files)}
        shards = [unique_shards[path] for path in data_files]
        self.rows = ConcatDataset(shards) if shards else []
        if 0 < max_samples < len(self.rows):
            if config.get("shuffle", False):
                rng = np.random.default_rng(config.get("seed"))
                indices = rng.choice(len(self.rows), size=max_samples, replace=False).tolist()
            else:
                indices = range(max_samples)
            self.rows = Subset(self.rows, indices)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # collate_fn needs the same top-level keys even for a mixed validation batch.
        row.pop("__index_level_0__", None)
        row.setdefault("agent_name", "single_turn_agent")
        # Keep the source identifier in extra_info, and use an integer trace
        # index across tasks and repeated TMax prompts.
        row["index"] = index
        return row
