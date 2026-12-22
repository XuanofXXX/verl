"""Use the V1 dataloader's existing lookahead without advancing its sampler."""

from examples.tmax.pool_client import coordinator, prefetch
from verl.utils.dataset.rl_dataset import RLHFDataset


class PooledTMaxDataset(RLHFDataset):
    def rollout_context(self):
        import ray

        return coordinator(self.config.pool_agent_config, self.config.pool_log_dir, ray.util.get_node_ip_address())

    def __getitem__(self, item):
        row = super().__getitem__(item)
        # V1 uses the same dataset class for test rows with fixed ME2B templates.
        if row.get("agent_name", "tmax") == "tmax":
            prefetch(self.config.pool_log_dir, row["extra_info"]["task_sha256"])
        return row
