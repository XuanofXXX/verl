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

"""Mergeable router-logit diagnostics, without retaining token activations."""

import math

import torch
import torch.nn.functional as F

# Sixteen logarithmic bins per octave cover every positive finite FP32 value.
# Bin zero holds exact ties. Geometric bin midpoints approximate positive
# percentiles to about 2.2%; merging counts preserves token weighting across
# microbatches and parallel ranks, unlike averaging their percentiles.
_LOG2_MIN = -150
_BINS_PER_OCTAVE = 16
_NUM_BINS = (128 - _LOG2_MIN) * _BINS_PER_OCTAVE + 1
# Scalar slots: total tokens, finite tokens, std sum, valid mass tokens,
# mass-regret sum, valid mismatch tokens, mismatch mass-regret sum.
_NUM_MOMENTS = 7
_STATE_SIZE = _NUM_MOMENTS + 2 * _NUM_BINS


class RouterMetricsAccumulator:
    """Accumulate valid response-token diagnostics for one MoE layer.

    Collection follows routing-drift's replay mask, excluding padding, sentinel
    routes, and backward recomputation. Histograms have fixed memory cost.
    """

    def __init__(self):
        self.state: torch.Tensor | None = None

    def reset(self):
        """Release statistics after the engine exports the current batch."""
        self.state = None

    @staticmethod
    def empty_state(num_layers, *, device, dtype):
        """Allocate aggregate row zero followed by absolute layer-index rows."""
        return torch.zeros(num_layers + 1, _STATE_SIZE, device=device, dtype=dtype)

    @torch.no_grad()
    def record(self, logits, rollout_indices, native_indices, score_function="softmax", *, valid=None):
        """Measure the raw top-k boundary and rollout's relative gate-mass loss.

        Gate mass is evaluated before selected-expert renormalization, using
        the current actor's softmax or sigmoid scores for both sets. The loss
        is 1 - mass(rollout) / mass(native). Biased/group-limited routing can
        produce negative values when native selection does not maximize mass.
        Margins describe raw-logit ranks, before routing bias/group constraints.
        """
        z = logits.detach().float()
        if self.state is None:
            dtype = torch.float64 if z.device.type in ("cpu", "cuda") else torch.float32
            self.state = torch.zeros(_STATE_SIZE, device=z.device, dtype=dtype)
        if valid is None:
            valid = torch.ones(z.shape[0], device=z.device, dtype=torch.bool)
        self.state[0] += valid.sum()
        finite = valid & torch.isfinite(z).all(dim=-1)
        self.state[1] += finite.sum()
        rollout_indices = rollout_indices.masked_fill(~finite[:, None], 0)
        native_indices = native_indices.masked_fill(~finite[:, None], 0)
        std = z.std(dim=-1, correction=0)
        self.state[2] += std.masked_fill(~finite, 0).sum(dtype=self.state.dtype)
        topk = native_indices.shape[-1]
        if 0 < topk < z.shape[-1]:
            boundary = z.topk(topk + 1, dim=-1).values
            margin = boundary[:, -2] - boundary[:, -1]
            relative_margin = margin / std.clamp_min(torch.finfo(torch.float32).tiny)
            for idx, values in enumerate((margin, relative_margin)):
                include = finite & torch.isfinite(values)
                values = values.masked_fill(~include, 0)
                # frexp also preserves FP32 subnormals without an FP64 cast.
                mantissa, exponent = torch.frexp(values)
                log_values = mantissa.clamp_min(0.5).log2() + exponent
                bins = ((log_values - _LOG2_MIN) * _BINS_PER_OCTAVE).floor().long() + 1
                bins = torch.where(values == 0, 0, bins).clamp(0, _NUM_BINS - 1)
                start = _NUM_MOMENTS + idx * _NUM_BINS
                self.state[start : start + _NUM_BINS].scatter_add_(0, bins, include.to(self.state.dtype))

        if score_function == "softmax":
            # The full-softmax denominator cancels in the mass ratio. Center
            # first so a large common logit offset does not erase small gaps.
            log_scores = z - z.max(dim=-1, keepdim=True).values
        elif score_function == "sigmoid":
            log_scores = F.logsigmoid(z)
        else:
            raise ValueError(f"Invalid score_function: {score_function}")
        rollout_mass = log_scores.gather(1, rollout_indices).logsumexp(dim=-1)
        native_mass = log_scores.gather(1, native_indices).logsumexp(dim=-1)
        regret = -torch.expm1(rollout_mass - native_mass)
        mismatch = (rollout_indices.sort(dim=-1).values != native_indices.sort(dim=-1).values).any(dim=-1)
        regret = torch.where(mismatch, regret, 0.0)
        valid_mass = finite & torch.isfinite(regret)
        self.state[3] += valid_mass.sum()
        self.state[4] += regret.masked_fill(~valid_mass, 0).sum(dtype=self.state.dtype)
        mismatch = mismatch & valid_mass
        self.state[5] += mismatch.sum()
        self.state[6] += regret.masked_fill(~mismatch, 0).sum(dtype=self.state.dtype)


def _histogram_percentiles(histogram):
    """Return nearest-rank p1/p5/p50 estimates from a merged histogram."""
    count = histogram.sum().item()
    if not count:
        return {}
    cumulative = histogram.cumsum(dim=-1)
    result = {}
    for percentile in (1, 5, 50):
        rank = math.ceil(count * percentile / 100)
        index = int(torch.searchsorted(cumulative, cumulative.new_tensor(rank)).item())
        result[percentile] = 0.0 if index == 0 else 2 ** (_LOG2_MIN + (index - 0.5) / _BINS_PER_OCTAVE)
    return result


def format_router_metrics(state):
    """Export global and per-layer scalars after parallel histogram reduction.

    Percentiles describe an engine batch at its current weights. The existing
    trainer reducer averages these scalars if a step has multiple updates.
    """
    metrics = {}
    for index, row in enumerate(state.cpu()):
        total, finite, std_sum, mass_count, mass_sum, mismatch_count, mismatch_sum = row[:_NUM_MOMENTS].tolist()
        if not total:
            continue
        router_metrics = {}
        drift_prefix = "routing_drift/gate_mass_regret"
        if index:
            drift_prefix = f"gate_mass_regret_per_layer/layer_{index - 1:02d}"
        router_metrics["nonfinite_logits_ratio"] = [1 - finite / total]
        if finite:
            router_metrics["logits_std_mean"] = [std_sum / finite]
        for idx, name in enumerate(("margin", "margin_rel")):
            start = _NUM_MOMENTS + idx * _NUM_BINS
            for percentile, value in _histogram_percentiles(row[start : start + _NUM_BINS]).items():
                router_metrics[f"{name}_p{percentile}"] = [value]
        # Group each diagnostic across layers, including after the trainer adds numeric_.
        for name, value in router_metrics.items():
            key = f"router/{name}" if index == 0 else f"router_{name}_per_layer/layer_{index - 1:02d}"
            metrics[key] = value
        if mass_count:
            metrics[f"{drift_prefix}_mean"] = [mass_sum / mass_count]
            metrics[f"{drift_prefix}_mismatch_mean"] = [mismatch_sum / mismatch_count if mismatch_count else 0.0]
    return metrics
