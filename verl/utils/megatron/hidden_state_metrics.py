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

"""Selected module-output statistics without retaining hidden-state tensors."""

from contextlib import contextmanager
from fnmatch import fnmatchcase
from functools import wraps

import torch

from .parameter_metrics import named_metric_modules, reduce_parameter_moments, tensor_moments


class HiddenStateMetricsCollector:
    """Reduce the primary output of selected modules during original forwards.

    Tensor outputs and the first entry of tuple/list outputs are supported;
    auxiliary outputs such as a separately returned bias are not measured.
    Statistics cover observed output elements, including padding and any
    parallel replicas: mean/RMS are element-weighted, while L1/L2 also scale
    with the observed element count. These are not per-response-token metrics.
    Only five detached scalars per module survive a hook; tensor conversion
    uses bounded chunks, including for noncontiguous outputs.
    """

    def __init__(self, modules, *, include, chunk_size=1048576, device="cpu"):
        self.modules = modules
        self.include = include
        self.chunk_size = chunk_size
        self.device = device
        self.statistics = {"hidden_state": {}}
        self.handles = []
        self.active = False

    def _hook(self, name):
        @torch.no_grad()
        def record(module, inputs, output):
            if not self.active:
                return
            while isinstance(output, (tuple, list)) and output:
                output = output[0]
            if not isinstance(output, torch.Tensor) or not output.is_floating_point():
                return
            moments = tensor_moments(output, self.chunk_size)
            previous = self.statistics["hidden_state"].get(name)
            if previous is not None:
                moments[:4] += previous[:4]
                moments[4] = torch.maximum(moments[4], previous[4])
            self.statistics["hidden_state"][name] = moments

        return record

    def __enter__(self):
        try:
            for name, module in named_metric_modules(self.modules):
                if any(fnmatchcase(name, pattern) for pattern in self.include):
                    self.handles.append(module.register_forward_hook(self._hook(name)))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.active = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if exc_type is not None:
            self.statistics["hidden_state"].clear()

    @contextmanager
    def observe_forward(self):
        """Enable hooks only inside a scheduled original forward, not backward."""
        previous = self.active
        self.active = True
        try:
            yield
        finally:
            self.active = previous

    def wrap_forward_step(self, forward_step):
        @wraps(forward_step)
        def observed_forward_step(*args, **kwargs):
            with self.observe_forward():
                return forward_step(*args, **kwargs)

        return observed_forward_step

    def finish(self):
        return reduce_parameter_moments(self.statistics, device=self.device, families=("hidden_state",))
