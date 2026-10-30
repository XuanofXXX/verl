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

"""Per-module parameter, unscaled-gradient, and actual optimizer-update metrics."""

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
import torch.distributed as dist


def _tensor_chunks(tensor, chunk_size):
    """Flatten in bounded chunks, including noncontiguous activation outputs."""
    if tensor.numel() <= chunk_size:
        yield tensor.reshape(-1)
    elif tensor.is_contiguous():
        yield from tensor.view(-1).split(chunk_size)
    else:
        dimension = next(index for index, size in enumerate(tensor.shape) if size > 1)
        slice_size = tensor.numel() // tensor.shape[dimension]
        for chunk in tensor.split(max(1, chunk_size // slice_size), dim=dimension):
            yield from _tensor_chunks(chunk, chunk_size)


def tensor_moments(tensor, chunk_size=1048576):
    """Return mergeable (count, sum, absolute sum, squared sum, absolute max).

    FP64 reductions and bounded chunks avoid a full-size FP32/FP64 model copy.
    Nonfinite values remain visible in the resulting diagnostics.
    """
    tensor = tensor.detach()
    moments = torch.zeros(5, dtype=torch.float64, device=tensor.device)
    for chunk in _tensor_chunks(tensor, chunk_size):
        values = chunk.double()
        moments[0] += chunk.numel()
        moments[1] += values.sum()
        moments[2] += values.abs().sum()
        moments[3] += values.square().sum()
        if chunk.numel():
            moments[4] = torch.maximum(moments[4], values.abs().max())
    return moments


def named_metric_modules(modules):
    """Yield global module names, stripping wrappers and local expert indices.

    Expert projections are aggregated across their experts, matching grouped
    MLP modules. Sequential experts use the same names; local expert indices
    and virtual-pipeline chunk indices never become global module identities.
    """
    seen = set()
    for chunk in modules:
        while hasattr(chunk, "module"):
            chunk = chunk.module
        submodules = dict(chunk.named_modules())
        layer_names = {
            name: re.sub(r"\d+$", str(module.layer_number - 1), name)
            for name, module in submodules.items()
            if re.search(r"(?:^|\.)layers\.\d+$", name) and getattr(module, "layer_number", None) is not None
        }
        for name, module in submodules.items():
            canonical = name
            for local, global_name in layer_names.items():
                if name == local or name.startswith(local + "."):
                    canonical = global_name + name[len(local) :]
                    break
            canonical = re.sub(r"\.experts\.local_experts\.\d+(?=\.|$)", ".experts", canonical)
            if id(module) not in seen:
                seen.add(id(module))
                yield canonical or "model", module


def module_parameter_names(modules):
    """Map each parameter to the global name of its immediate owning module."""
    names = {}
    for canonical, module in named_metric_modules(modules):
        for _, parameter in module.named_parameters(recurse=False):
            names.setdefault(parameter, canonical)
    return names


@dataclass
class ParameterShard:
    """One unique optimizer-owned slice of a named model parameter."""

    name: str
    model_parameter: torch.Tensor
    optimizer_parameter: torch.Tensor
    start: int
    end: int

    def model_values(self):
        """Read the corresponding forward-model weights before the step."""
        return self.model_parameter.detach().view(-1)[self.start : self.end]

    def gradient(self):
        """Read prepared optimizer gradients, including decoupled gradients."""
        gradient = getattr(self.optimizer_parameter, "decoupled_grad", None)
        if gradient is None:
            gradient = self.optimizer_parameter.grad
        return gradient


def optimizer_parameter_shards(optimizer, names, is_unique=lambda parameter, sharded: True, sharded=False):
    """Walk chained, distributed, FP16-master, and FP32 optimizer layouts.

    DistributedOptimizer's range map describes only the reduce-scatter slice
    owned by this rank. Other portions of model.main_grad are not valid input.
    Layer-wise optimizers instead assign complete parameters to their owners.
    """
    children = getattr(optimizer, "chained_optimizers", None)
    if children is not None:
        sharded = sharded or hasattr(optimizer, "shard_params")
        for child in children:
            yield from optimizer_parameter_shards(child, names, is_unique, sharded)
        return
    if getattr(optimizer, "is_stub_optimizer", False):
        return
    distributed = hasattr(optimizer, "model_param_gbuf_map")
    if distributed and getattr(optimizer, "distributed_optimizer_instance_id", 0) != 0:
        return

    pairs = []
    if distributed:
        for model_groups, main_groups in (
            (optimizer.model_float16_groups, optimizer.shard_fp32_from_float16_groups),
            (optimizer.model_fp32_groups, optimizer.shard_fp32_groups),
        ):
            for model_group, main_group in zip(model_groups, main_groups, strict=True):
                pairs.extend(zip(model_group, main_group, strict=True))
    elif hasattr(optimizer, "float16_groups"):
        for model_group, main_group in zip(optimizer.float16_groups, optimizer.fp32_from_float16_groups, strict=True):
            pairs.extend(zip(model_group, main_group, strict=True))
        for group in optimizer.fp32_from_fp32_groups:
            pairs.extend((parameter, parameter) for parameter in group)
    else:
        inner = getattr(optimizer, "optimizer", optimizer)
        if inner is not None:
            for group in inner.param_groups:
                pairs.extend((parameter, parameter) for parameter in group["params"])

    seen = set()
    for model, main in pairs:
        if model in seen or model not in names or not is_unique(model, sharded or distributed):
            continue
        seen.add(model)
        if main is None:
            raise NotImplementedError("Parameter metrics require explicit optimizer master weights")
        if distributed:
            owned = optimizer._get_model_param_range_map(model)["param"]
            start, end = owned.start, owned.end
        else:
            start, end = 0, model.numel()
        if main.numel() != end - start:
            raise ValueError(f"Optimizer shard does not match model slice for {names[model]}")
        yield ParameterShard(names[model], model, main, start, end)


def megatron_unique_parameter(parameter, sharded):
    """Exclude shared and TP/ETP replicas, plus DP replicas of unsharded optimizers."""
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate

    if getattr(parameter, "shared", False):
        return False
    if not param_is_not_tensor_parallel_duplicate(
        parameter,
        tp_group=mpu.get_tensor_model_parallel_group(),
        expert_tp_group=mpu.get_expert_tensor_parallel_group(),
    ):
        return False
    if sharded:
        return True
    group = (
        mpu.get_data_parallel_group(with_context_parallel=True)
        if getattr(parameter, "allreduce", True)
        else mpu.get_expert_data_parallel_group()
    )
    return dist.get_rank(group) == 0


def reduce_parameter_moments(statistics, *, device, families=("param", "grad", "update")):
    """Merge sufficient statistics, then derive correctly weighted module metrics."""
    names = sorted({name for family in statistics.values() for name in family})
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, names)
        names = sorted({name for rank_names in gathered for name in rank_names})
    if not names:
        return {}
    indices = {family: index for index, family in enumerate(families)}
    rows = []
    for family in families:
        local = statistics[family]
        local_device = next(iter(local.values())).device if local else "cpu"
        zero = torch.zeros(5, device=local_device, dtype=torch.float64)
        rows.append(torch.stack([local.get(name, zero) for name in names]).to(device))
    rows = torch.stack(rows, dim=1)
    totals, maxima = rows[..., :4].contiguous(), rows[..., 4].contiguous()
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
    totals, maxima = totals.cpu(), maxima.cpu()
    metrics = {}
    total_grad_squared = totals[:, indices["grad"], 3].sum().item() if "grad" in indices else 0
    for index, name in enumerate(names):
        for family_index, family in enumerate(families):
            count, signed_sum, absolute_sum, squared_sum = totals[index, family_index].tolist()
            if not count:
                continue
            values = {
                "mean": signed_sum / count,
                "absmax": maxima[index, family_index].item(),
                "mean_abs": absolute_sum / count,
                "rms": math.sqrt(squared_sum / count),
                "l1": absolute_sum,
                "l2": math.sqrt(squared_sum),
            }
            metrics.update({f"{family}_{stat}/{name}": [value] for stat, value in values.items()})
        if (
            "param" in indices
            and "update" in indices
            and totals[index, indices["param"], 0]
            and totals[index, indices["update"], 0]
        ):
            baseline_squared = totals[index, indices["param"], 3].item()
            metrics[f"update_relative_l2/{name}"] = [
                math.sqrt(totals[index, indices["update"], 3].item()) / max(math.sqrt(baseline_squared), 1e-12)
            ]
        if "grad" in indices and totals[index, indices["grad"], 0]:
            metrics[f"grad_l2_fraction/{name}"] = [
                totals[index, indices["grad"], 3].item() / total_grad_squared if total_grad_squared else 0.0
            ]
    return metrics


class ParameterMetricsCollector:
    """Observe an optimizer step without changing its gradient preparation or clipping.

    Param metrics describe pre-step forward-model weights. Grad metrics use
    prepared/unscaled optimizer gradients before clipping. Update metrics are
    exact after-minus-before optimizer weights (FP32 master weights for mixed
    precision), including momentum, weight decay and floating-point rounding.
    Each family has its own module globs. CPU snapshots cover only selected
    update shards; no full-model GPU clone is retained. Snapshots are released
    immediately after each delta is reduced. Gradient L2 fractions use the
    total squared norm of the selected gradient modules as their denominator.
    """

    def __init__(
        self,
        modules,
        optimizer,
        *,
        include=("*",),
        gradient_include=None,
        update_include=None,
        chunk_size=1048576,
        is_unique=None,
        device="cpu",
    ):
        self.modules = modules
        self.optimizer = optimizer
        self.includes = {
            "param": include,
            "grad": include if gradient_include is None else gradient_include,
            "update": include if update_include is None else update_include,
        }
        self.chunk_size = chunk_size
        self.is_unique = is_unique or (lambda parameter, sharded: True)
        self.device = device
        self.statistics = {family: {} for family in ("param", "grad", "update")}
        self.snapshots = []

    def _matches(self, family, name):
        return any(fnmatchcase(name, pattern) for pattern in self.includes[family])

    def _add(self, family, name, tensor):
        moments = tensor_moments(tensor, self.chunk_size)
        previous = self.statistics[family].get(name)
        if previous is not None:
            moments[:4] += previous[:4]
            moments[4] = torch.maximum(moments[4], previous[4])
        self.statistics[family][name] = moments

    @torch.no_grad()
    def before_step(self):
        """Capture local model moments, prepared gradients and exact CPU snapshots."""
        names = module_parameter_names(self.modules)
        # Filter before looking up optimizer ranges or touching tensor data.
        names = {
            parameter: name for parameter, name in names.items() if any(self._matches(f, name) for f in self.includes)
        }
        for shard in optimizer_parameter_shards(self.optimizer, names, self.is_unique):
            if self._matches("param", shard.name) or self._matches("update", shard.name):
                # Updates need a baseline only for their relative L2 metric.
                self._add("param", shard.name, shard.model_values())
            if self._matches("grad", shard.name):
                gradient = shard.gradient()
                if gradient is not None:
                    self._add("grad", shard.name, gradient)
            if self._matches("update", shard.name):
                snapshot = shard.optimizer_parameter.detach().to(device="cpu", copy=True)
                self.snapshots.append((shard, snapshot))

    @contextmanager
    def observe(self):
        """Run capture after prepare_grads, without calling preparation twice."""
        prepare = getattr(self.optimizer, "prepare_grads", None)
        if prepare is None:
            try:
                self.before_step()
                yield
            except BaseException:
                self.snapshots.clear()
                raise
            return
        had_override = "prepare_grads" in vars(self.optimizer)
        old_override = vars(self.optimizer).get("prepare_grads")

        def prepare_and_capture(*args, **kwargs):
            result = prepare(*args, **kwargs)
            self.before_step()
            return result

        self.optimizer.prepare_grads = prepare_and_capture
        try:
            yield
        except BaseException:
            self.snapshots.clear()
            raise
        finally:
            if had_override:
                self.optimizer.prepare_grads = old_override
            else:
                del self.optimizer.prepare_grads

    @torch.no_grad()
    def finish(self):
        """Measure actual weight deltas in CPU chunks and export global scalars."""
        while self.snapshots:
            shard, before = self.snapshots.pop()
            current = shard.optimizer_parameter.detach().view(-1)
            before = before.view(-1)
            for start in range(0, current.numel(), self.chunk_size):
                after = current[start : start + self.chunk_size].to(device="cpu", copy=True)
                delta = after.double() - before[start : start + self.chunk_size].double()
                self._add("update", shard.name, delta)
        metrics = reduce_parameter_moments(self.statistics, device=self.device)
        # Internal update baselines must not publish unrequested param metrics.
        return {
            key: value
            for key, value in metrics.items()
            if not key.startswith("param_") or self._matches("param", key.split("/", 1)[1])
        }
