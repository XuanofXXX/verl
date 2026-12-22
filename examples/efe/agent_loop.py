"""Reuse terminal token accounting; substitute EFE's separate replay verifier."""

from omegaconf import OmegaConf

from examples.tmax.agent_loop import TMaxAgentLoop
from examples.tmax.remote_sandbox import RemoteHarborSandbox


class RemoteEFESandbox(RemoteHarborSandbox):
    worker_module = "examples.efe.worker"


class EFEAgentLoop(TMaxAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, sandbox_backend="me2b", **kwargs)
        overrides = OmegaConf.select(self.config, "efe.sandbox", default={})
        if OmegaConf.is_config(overrides):
            overrides = OmegaConf.to_container(overrides, resolve=True)
        self.sandbox_config.update(overrides)
        self.sandbox_class = RemoteEFESandbox

    async def run(self, *args, **kwargs):
        output = await super().run(*args, **kwargs)
        for suffix in ("stop_reason", "trial_dir"):
            output.extra_fields[f"efe_{suffix}"] = output.extra_fields.pop(f"tmax_{suffix}")
        output.extra_fields["official_environment"] = False
        return output
