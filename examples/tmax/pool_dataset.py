"""Use the V1 dataloader's existing lookahead without advancing its sampler."""

from examples.tmax.pool_client import coordinator, prefetch
from verl.utils.dataset.rl_dataset import RLHFDataset


class PooledTMaxDataset(RLHFDataset):
    def rollout_context(self):
        import ray

        return coordinator(self.config.pool_agent_config, self.config.pool_log_dir, ray.util.get_node_ip_address())

    def __getitem__(self, item):
        row = super().__getitem__(item)
        prefetch(self.config.pool_log_dir, row["extra_info"]["task_sha256"])
        return row
