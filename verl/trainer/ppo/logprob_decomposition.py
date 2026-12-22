# Copyright 2026 Individual Contributor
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

"""R3 log-ratio diagnostics using the frozen PPO old-policy anchor."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch

from verl.utils import tensordict_utils as tu
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions
from verl.workers.utils.padding import no_padding_2_padding


def logprob_decomposition_enabled(config, step: int | None = None, *, v1: bool = False) -> bool:
    actor = config.actor_rollout_ref.actor
    if actor.strategy != "megatron":
        return False
    replay = actor.megatron.router_replay
    interval = replay.get("logprob_decomposition_interval", 0)
    if not interval:
        return False
    if interval < 0 or not (replay.mode == "R3" or (v1 and replay.mode in ("disabled", "R2.5"))):
        raise ValueError("logprob decomposition requires a positive interval and R3 (or native routing / R2.5 on V1)")
    if replay.get("rollout_layers") is not None or replay.get("naive_layers") is not None:
        raise ValueError("logprob decomposition does not support layer-selective R3")
    rollout = config.actor_rollout_ref.rollout
    if not rollout.calculate_log_probs or not rollout.enable_rollout_routing_replay:
        raise ValueError("logprob decomposition requires rollout log probabilities and rollout routing capture")
    correction = config.algorithm.get("rollout_correction", {}) or {}
    if correction.get("bypass_mode", False) and not (v1 and replay.mode in ("disabled", "R3")):
        raise ValueError("logprob decomposition requires bypass_mode=false except for native routing or full R3 on V1")
    return step is None or step % interval == 0


def sample_decomposition_sessions(keys, tags, fraction: float, seed: int) -> list[bool]:
    """Choose complete rollout sessions before inference, including all their output rows."""
    if not 0 < fraction <= 1:
        raise ValueError("logprob_decomposition_sample_fraction must be in (0, 1]")
    sessions = defaultdict(set)
    row_sessions = []
    for key, tag in zip(keys, tags, strict=True):
        if tag.get("is_padding", False):
            row_sessions.append(None)
            continue
        prompt, session, _ = key.rsplit("_", 2)
        sessions[prompt].add(session)
        row_sessions.append((prompt, session))
    rng = random.Random(seed)
    selected = set()
    prompts = sorted(sessions)
    rng.shuffle(prompts)
    total = 0
    for prompt in prompts:
        ids = sessions[prompt]
        # Apportion the local batch quota across prompts, including incomplete groups.
        quota = math.ceil((total + len(ids)) * fraction) - math.ceil(total * fraction)
        total += len(ids)
        for session in rng.sample(sorted(ids), quota):
            selected.add((prompt, session))
    return [session in selected for session in row_sessions]


def balance_sampled_rows(lengths, sampled, dp_mapping, gpus_per_node):
    """Balance native rows first, then fill the equal-size training shards.

    The mapping follows Actor worker order. Only group DPs by node when each
    replica fits on one node. A spanning replica still gets DP-level balancing.
    """
    dp_size = max(dp_mapping) + 1
    if len(lengths) != len(sampled) or len(lengths) % dp_size:
        raise ValueError("R3 dispatch requires aligned rows and equal-sized DP shards")
    costs = calculate_workload(torch.tensor(lengths, dtype=torch.int64)).tolist()
    chosen = [i for i, take in enumerate(sampled) if take]
    width = len(lengths) // dp_size
    if not chosen or dp_size == 1:
        return [list(range(i * width, (i + 1) * width)) for i in range(dp_size)]

    # Zero-cost placeholders occur in one KK round, so counts differ by at most one.
    weights = [costs[i] for i in chosen] + [0] * (-len(chosen) % dp_size)
    groups = get_seqlen_balanced_partitions(weights, dp_size, equal_size=True)
    shards = [[chosen[j] for j in group if j < len(chosen)] for group in groups]
    loads = [sum(costs[i] for i in shard) for shard in shards]

    # Pair heavy and light sampled shards on each host, using the actual DP rank
    # mapping (TP/CP ranks repeat the same DP). Never assume DP == global rank.
    hosts = defaultdict(set)
    for rank, dp in enumerate(dp_mapping):
        hosts[rank // gpus_per_node].add(dp)
    if sum(map(len, hosts.values())) == dp_size:
        slots = {host: sorted(dps, reverse=True) for host, dps in hosts.items()}
        totals = {host: 0 for host in slots}
        assigned = [None] * dp_size
        for i in sorted(range(dp_size), key=lambda i: (len(shards[i]), loads[i]), reverse=True):
            host = min((h for h in slots if slots[h]), key=lambda h: (-len(slots[h]), totals[h], h))
            assigned[slots[host].pop()] = shards[i]
            totals[host] += loads[i]
        shards = assigned

    # Complete the partial round with short rows before balancing the full batch.
    remaining = sorted((i for i, take in enumerate(sampled) if not take), key=costs.__getitem__, reverse=True)
    for shard in shards:
        if len(shard) < len(weights) // dp_size:
            shard.append(remaining.pop())

    # Treat each partially filled shard as one indivisible item. A common
    # offset puts all these items in the same KK round, one per final shard.
    if remaining:
        offset = max(costs) + 1
        anchors = [offset + sum(costs[i] for i in shard) for shard in shards]
        combined = anchors + [costs[i] for i in remaining]
        for group in get_seqlen_balanced_partitions(combined, dp_size, equal_size=True):
            anchor, *rest = sorted(group)
            shards[anchor].extend(remaining[i - dp_size] for i in rest)
    return [sorted(shard) for shard in shards]


def _system_group(oldest, newest, anchor):
    if oldest == newest == anchor:
        return "system"
    if oldest is not None and newest is not None and 0 <= oldest <= newest <= anchor and oldest < anchor:
        return "async_stale_system_diff"
    return None


def _cross_metrics(routing, parameter, system, total):
    r, s, h, direct = (v.double() for v in (routing, parameter, system, total))
    finite = torch.isfinite(r) & torch.isfinite(s) & torch.isfinite(h) & torch.isfinite(direct)
    r, s, h, direct = (x[finite] for x in (r, s, h, direct))
    raw = {
        "n_tokens": r.numel(),
        "invalid_tokens": routing.numel() - r.numel(),
        "sum_rs": r.dot(s).item(),
        "sum_rh": r.dot(h).item(),
        "sum_sh": s.dot(h).item(),
        "sum_r2": r.dot(r).item(),
        "sum_s2": s.dot(s).item(),
        "sum_h2": h.dot(h).item(),
        "sum_total2": direct.dot(direct).item(),
    }
    return {f"r3_logprob/cross/{name}": value for name, value in raw.items()}


def _record_distribution(metrics, prefix, values):
    metrics[f"{prefix}/count"] = values.numel()
    if values.numel():
        absolute = values.abs()
        stats = {
            "mean": values.mean(),
            "min": values.min(),
            "max": values.max(),
            "std": values.std(correction=0),
            "l1": absolute.sum(),
            "l2": torch.linalg.vector_norm(values),
            "absmean": absolute.mean(),
            "rms": values.square().mean().sqrt(),
            "absmax": absolute.max(),
        }
        metrics.update({f"{prefix}/{key}": value.item() for key, value in stats.items()})


@torch.no_grad()
def compute_logprob_decomposition_metrics(
    training_log_probs: torch.Tensor,
    replay_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    sampled_rows: torch.Tensor | None = None,
    training_old_log_probs: torch.Tensor | None = None,
    old_policy_version: int | None = None,
    rollout_version_bounds: Sequence[tuple[int | None, int | None]] | None = None,
) -> dict[str, float]:
    """Summarize signed log ratios over valid response tokens and sequence sums.

    f_theta(z_train), f_theta(z_q), f_0(z_q), f_q(z_q) must use the same
    tokens and temperature. theta is the actor at the training forward;
    f_0 is the frozen old-logprob anchor, not the reference/KL policy.
    L1/L2 are vector norms; absmean/RMS are their size-normalized counterparts.
    Sequence statistics give each nonempty response equal weight; token
    statistics weight each valid token equally. Masked entries are never used.
    """
    mask = response_mask.bool()
    logs = (training_log_probs, replay_log_probs, old_log_probs, rollout_log_probs)
    if mask.ndim != 2 or any(t.shape != mask.shape for t in logs):
        raise ValueError("logprob decomposition expects aligned [batch, response_length] tensors")
    training, replay, old, rollout = (t.detach().float() for t in logs)
    terms = {
        "routing": training - replay,
        "parameter": replay - old,
        "system": old - rollout,
        "total": training - rollout,
        # Combine per token before taking norms; component RMS values are not additive.
        "replay_residual": replay - rollout,
    }
    if training_old_log_probs is not None:
        if training_old_log_probs.shape != mask.shape:
            raise ValueError("training_old_log_probs must match the response mask")
        terms["routing_old"] = training_old_log_probs.detach().float() - old
    term_masks = {}
    if old_policy_version is not None:
        if rollout_version_bounds is None or len(rollout_version_bounds) != mask.size(0):
            raise ValueError("async logprob decomposition requires one pair of rollout version bounds per trajectory")
        groups = [_system_group(oldest, newest, old_policy_version) for oldest, newest in rollout_version_bounds]
        terms["async_stale_system_diff"] = terms["system"]
        for name in ("system", "async_stale_system_diff"):
            rows = [group == name for group in groups]
            term_masks[name] = mask & torch.tensor(rows, dtype=torch.bool, device=mask.device)[:, None]

    # Only terms involving the training path and the sampled decomposition's
    # parameter component use the diagnostic subset. Residual and system use all rows.
    observed = mask
    metrics = {}
    if sampled_rows is not None:
        observed = mask & sampled_rows.to(mask.device).bool()[:, None]
        for name in ("routing", "routing_old", "parameter", "total"):
            term_masks[name] = observed
        metrics.update(_cross_metrics(*(terms[name][observed] for name in ("routing", "parameter", "system", "total"))))
    for name, term in terms.items():
        valid = term_masks.get(name, mask)
        for level, values in (
            ("token", term[valid]),
            ("sequence", term.masked_fill(~valid, 0).sum(dim=-1)[valid.any(dim=-1)]),
        ):
            _record_distribution(metrics, f"r3_logprob/{name}/{level}", values)
    residual = (terms["routing"] + terms["parameter"] + terms["system"] - terms["total"])[observed]
    if residual.numel():
        metrics["r3_logprob/closure_absmax"] = residual.abs().max().item()
    return metrics


def response_log_probs_cpu(scores, data):
    """Copy only response scores, with the same one-token shift as response_from_nested."""
    scores = scores.detach()
    response_mask = data["response_mask"]
    if not response_mask.is_nested:
        # DataProto keeps response fields padded even when the model scores are packed.
        return no_padding_2_padding(scores, data).cpu()
    offsets = response_mask.offsets().cpu()
    # Slice with host offsets so that individual rows never synchronize the device.
    ends = scores.offsets()[1:].cpu().tolist()
    lengths = offsets.diff().tolist()
    values = scores.values()
    rows = [values[end - length - 1 : end - 1] for end, length in zip(ends, lengths, strict=True)]
    return torch.nested.nested_tensor_from_jagged(torch.cat(rows).cpu(), offsets=offsets - offsets[0])


def _record_policy_update_ratio(metrics, level, log_ratios):
    """Keep the original ratio mean and pool both raw moments in log space."""
    prefix = f"r3_logprob/policy_update_ratio/{level}/"
    finite = log_ratios[torch.isfinite(log_ratios)]
    _record_distribution(metrics, f"r3_logprob/staleness_log_diff/{level}", finite)
    metrics[prefix + "count"] = finite.numel()
    metrics[prefix + "invalid_count"] = log_ratios.numel() - finite.numel()
    if finite.numel():
        for stat, power in (("mean", 1), ("rms", 2)):
            values = finite if power == 1 else 2 * finite
            log_stat = (values.logsumexp(0) - math.log(finite.numel())) / power
            metrics[prefix + f"log_{stat}_ratio"] = log_stat.item()
            metrics[prefix + stat] = log_stat.exp().item()
        metrics[prefix + "mean_log_ratio"] = metrics[f"r3_logprob/staleness_log_diff/{level}/mean"]


def token_flip_config(config):
    """Only compare vanilla PPO with independent per-token TIS or IcePop weights."""
    from verl.trainer.ppo.rollout_corr_helper import _parse_rollout_is_threshold

    actor = config.actor_rollout_ref.actor
    correction = config.algorithm.get("rollout_correction") or {}
    threshold = correction.get("rollout_is_threshold", 2.0)
    if (
        correction.get("bypass_mode", False)
        or correction.get("rollout_is") != "token"
        or threshold is None
        or correction.get("rollout_is_batch_normalize", False)
        or correction.get("rollout_rs")
        or actor.get("policy_loss", {}).get("loss_mode", "vanilla") != "vanilla"
    ):
        return None
    upper, lower = _parse_rollout_is_threshold(threshold)
    low, high = actor.get("clip_ratio_low"), actor.get("clip_ratio_high")
    return dict(
        upper=upper,
        lower=lower,
        low=actor.clip_ratio if low is None else low,
        high=actor.clip_ratio if high is None else high,
        dual=actor.get("clip_ratio_c", 3.0),
    )


def _ppo_token_coefficient(log_ratio, advantage, weight, cfg):
    """Derivative of the vanilla token surrogate w.r.t. new log p, before loss reduction."""
    ratio = log_ratio.clamp(-20, 20).exp()
    negative = advantage < 0
    active = torch.where(negative, ratio >= 1 - cfg["low"], ratio <= 1 + cfg["high"])
    active &= log_ratio.abs() <= 20
    # torch.minimum splits the gradient equally at the negative-advantage dual-clip boundary.
    loss, cap = -advantage * ratio, -advantage * cfg["dual"]
    active &= ~negative | (loss <= cap)
    return torch.where(active, loss * weight, 0.0) * torch.where(negative & (loss == cap), 0.5, 1.0)


_FLIP_SUMS = (
    "n_tokens",
    "invalid_tokens",
    "zero_adv_tokens",
    "on_to_off_count",
    "off_to_on_count",
    "sum_i",
    "sum_i2",
    "native_coeff_l1",
    "coeff_delta_l1",
)


def _add_token_flips(sums, cfg, native_log_ratio, b, c, d, advantage, native_weight):
    from verl.trainer.ppo.rollout_corr_helper import SAFETY_BOUND

    replay_log_ratio = b - c
    weight = (c - d).clamp(-SAFETY_BOUND, SAFETY_BOUND).exp()
    if cfg["lower"] is None:
        weight = weight.clamp(max=cfg["upper"])
    else:
        weight = weight.where((weight >= cfg["lower"]) & (weight <= cfg["upper"]), 0.0)
    native = _ppo_token_coefficient(native_log_ratio.float(), advantage, native_weight, cfg)
    replay = _ppo_token_coefficient(replay_log_ratio, advantage, weight, cfg)
    interaction = native_log_ratio - replay_log_ratio.double()
    finite = torch.isfinite(interaction) & torch.isfinite(d) & torch.isfinite(advantage) & torch.isfinite(native_weight)
    finite &= torch.isfinite(native) & torch.isfinite(replay)
    valid = finite & (advantage != 0)
    sums["invalid_tokens"] += (~finite).sum().item()
    sums["zero_adv_tokens"] += (finite & ~valid).sum().item()
    native, replay, interaction = native[valid].double(), replay[valid].double(), interaction[valid]
    sums["n_tokens"] += native.numel()
    sums["on_to_off_count"] += ((native != 0) & (replay == 0)).sum().item()
    sums["off_to_on_count"] += ((native == 0) & (replay != 0)).sum().item()
    sums["sum_i"] += interaction.sum().item()
    sums["sum_i2"] += interaction.square().sum().item()
    sums["native_coeff_l1"] += native.abs().sum().item()
    sums["coeff_delta_l1"] += (replay - native).abs().sum().item()


def _direction_sums():
    return {
        f"r3_logprob/direction/{side}/{key}": 0.0
        for side in ("positive", "negative")
        for key in ("rows", "sum_update", "reward_aligned")
    }


@torch.no_grad()
def preupdate_logprob_metrics(data, native, training_log_probs, *, diagnostic_replay=None):
    """Score the actual train/old paths. The optional native probe is a separate R3 diagnostic."""
    masks = data["response_mask"].cpu()
    training = response_log_probs_cpu(training_log_probs, data).unbind()
    rollout = data["rollout_log_probs"].cpu().unbind()
    sampled = data["r3_sampled"].cpu().tolist()
    # Bypass PPO uses rollout scores for loss. Compare policies at the same cycle
    # boundary as decoupled PPO, without substituting that denominator for the anchor.
    old_key = "old_log_probs"
    if tu.get_non_tensor_data(data, "r3_bypass", False):
        # Full R3 trains on the replay route, so its frozen training-route score is c.
        old_key = "r3_old_replay_log_probs" if diagnostic_replay is None else "r3_old_native_log_probs"
    training_old = data[old_key].cpu().unbind()
    if diagnostic_replay is None:
        old = training_old
        native_rows = iter(native.unbind() if native is not None else ())
    else:
        replay = diagnostic_replay.unbind()
        old = data["r3_old_replay_log_probs"].cpu().unbind()

    record_system = tu.get_non_tensor_data(data, "r3_record_system", True)
    anchor = tu.get_non_tensor_data(data, "r3_anchor_version", None)
    groups = ["system"] * len(sampled)
    terms = {
        name: []
        for name in ("routing", "routing_old", "parameter", "total", "replay_residual", "policy_update_log_ratio")
    }
    if diagnostic_replay is None:
        terms["native_minus_replay"] = []
    if record_system:
        terms["system"] = []
        if anchor is not None:
            # TransferQueue may represent fixed-width version pairs as a jagged tensor.
            groups = [_system_group(*pair.tolist(), anchor) for pair in data["r3_versions"].cpu().unbind()]
            terms["async_stale_system_diff"] = []

    sampled_system = []
    training_log_ratios = []
    flip = tu.get_non_tensor_data(data, "token_flip_config", None) if diagnostic_replay is not None else None
    if "router_shift_weights" in data or "routing_regret_weights" in data:
        flip = None
    advantages = data["advantages"].cpu().unbind() if "advantages" in data else None
    direction = _direction_sums() if advantages is not None else {}
    if flip is not None:
        weights = data["rollout_is_weights"].cpu().unbind()
        flip_sums = dict.fromkeys(_FLIP_SUMS, 0)
    for i, (mask, real) in enumerate(zip(masks.unbind(), data["r3_real"].cpu().tolist(), strict=True)):
        probe = None
        if diagnostic_replay is None and sampled[i]:
            probe = next(native_rows, None)
            if probe is None:
                raise RuntimeError("Missing sampled native log probabilities on the training output rank")
        if not real:
            continue
        indices = mask.nonzero().flatten()
        if not indices.numel():
            continue
        a = training[i].index_select(0, indices)
        actual_old = training_old[i].index_select(0, indices).double()
        training_log_ratios.append(a.double() - actual_old)
        a = a.float()
        b = a if diagnostic_replay is None else replay[i].index_select(0, indices).float()
        d = rollout[i].index_select(0, indices).float()
        terms["replay_residual"].append(b - d)
        if advantages is not None:
            # Per output, compare reward-signed historical drift with the change
            # already made by earlier updates. Use the cycle-start policy on the training route.
            adv = advantages[i].index_select(0, indices).double()
            history = (adv * (actual_old - d.double())).mean().item()
            update = (adv * training_log_ratios[-1]).mean().item()
            if history and math.isfinite(history) and math.isfinite(update):
                side = "positive" if history > 0 else "negative"
                prefix = f"r3_logprob/direction/{side}/"
                direction[prefix + "rows"] += 1
                direction[prefix + "sum_update"] += update
                direction[prefix + "reward_aligned"] += int(update > 0)
        group = groups[i] if record_system else None
        if group is not None or sampled[i] or flip is not None:
            c = old[i].index_select(0, indices).float()
            if flip is not None:
                _add_token_flips(
                    flip_sums,
                    flip,
                    training_log_ratios[-1],
                    b,
                    c,
                    d,
                    advantages[i].index_select(0, indices),
                    weights[i].index_select(0, indices),
                )
            system = c - d
            if group is not None:
                terms[group].append(system)
            if sampled[i]:
                if probe is not None:
                    terms["native_minus_replay"].append(probe.index_select(0, indices).float() - b)
                terms["routing"].append(a - b)
                # Both routing terms use actual minus replay: a - f = (a - b) + (b - c) - (f - c).
                terms["routing_old"].append(actual_old - c.double())
                terms["parameter"].append(b - c)
                terms["policy_update_log_ratio"].append(training_log_ratios[-1])
                terms["total"].append(a - d)
                sampled_system.append(system)

    metrics = direction
    if flip is not None:
        metrics.update({f"token_flip/{key}": value for key, value in flip_sums.items()})
    empty64 = torch.empty(0, dtype=torch.float64)
    _record_policy_update_ratio(metrics, "token", torch.cat(training_log_ratios) if training_log_ratios else empty64)
    # A response likelihood ratio is the product of its valid token ratios.
    sequence_logs = torch.stack([row.sum() for row in training_log_ratios]) if training_log_ratios else empty64
    _record_policy_update_ratio(metrics, "sequence", sequence_logs)
    tokens = {}
    empty = torch.empty(0, dtype=torch.float32)
    for name, rows in terms.items():
        tokens[name] = torch.cat(rows) if rows else empty
        sequences = torch.stack([row.sum() for row in rows]) if rows else empty
        _record_distribution(metrics, f"r3_logprob/{name}/token", tokens[name])
        _record_distribution(metrics, f"r3_logprob/{name}/sequence", sequences)
    h = torch.cat(sampled_system) if sampled_system else empty
    r, s, total = tokens["routing"], tokens["parameter"], tokens["total"]
    metrics.update(_cross_metrics(r, s, h, total))
    if total.numel():
        metrics["r3_logprob/closure_absmax"] = (r + s + h - total).abs().max().item()
    return metrics


_LOCAL_STEP_RMS_TERMS = (
    "routing",
    "routing_old",
    "native_minus_replay",
    "parameter",
    "policy_update_log_ratio",
    "total",
    "replay_residual",
    "system",
    "async_stale_system_diff",
)
_LOCAL_STEP_COUNT_TERMS = ("system", "async_stale_system_diff")


def extract_local_step_logprob_metrics(iter_metrics: dict[str, float], local_step: int) -> dict[str, float]:
    """Snapshot key r3_logprob metrics for one V1 local_trigger_step without extra forwards."""
    if (
        "r3_logprob/cross/n_tokens" not in iter_metrics
        and "r3_logprob/async_stale_system_diff/token/count" not in iter_metrics
    ):
        return {}

    prefix = f"r3_logprob/local_step/{local_step}/"
    out = {}
    for key, value in iter_metrics.items():
        if key.startswith("r3_logprob/cross/"):
            out[prefix + key.removeprefix("r3_logprob/")] = float(value)
    for name in _LOCAL_STEP_RMS_TERMS:
        rms_key = f"r3_logprob/{name}/token/rms"
        if rms_key in iter_metrics:
            out[f"{prefix}{name}/token/rms"] = float(iter_metrics[rms_key])
    for name in _LOCAL_STEP_COUNT_TERMS:
        count_key = f"r3_logprob/{name}/token/count"
        if count_key in iter_metrics:
            out[f"{prefix}{name}/token/count"] = float(iter_metrics[count_key])
    return out


def aggregate_logprob_decomposition_metrics(metric_values: dict[str, list[float]]) -> dict[str, float]:
    """Pool observed distributions by their own counts across DP shards or optimizer steps."""
    sampled = "r3_logprob/cross/n_tokens" in metric_values
    if not sampled and "r3_logprob/async_stale_system_diff/token/count" not in metric_values:
        return {}

    pooled = {}
    if "r3_logprob/direction/positive/rows" in metric_values:
        pooled.update({key: sum(metric_values[key]) for key in _direction_sums()})
        for side in ("positive", "negative"):
            prefix = f"r3_logprob/direction/{side}/"
            if count := pooled[prefix + "rows"]:
                pooled[prefix + "mean_update"] = pooled[prefix + "sum_update"] / count
                pooled[prefix + "aligned_fraction"] = pooled[prefix + "reward_aligned"] / count
    if "token_flip/n_tokens" in metric_values:
        # Both DP and V1 local steps pass through here. Always recompute from additive statistics.
        sums = {key: sum(metric_values[f"token_flip/{key}"]) for key in _FLIP_SUMS}
        if n := sums["n_tokens"]:
            sums["i_mean"] = sums["sum_i"] / n
            sums["i_rms"] = math.sqrt(sums["sum_i2"] / n)
            sums["on_to_off_rate"] = sums["on_to_off_count"] / n
            sums["off_to_on_rate"] = sums["off_to_on_count"] / n
        if sums["native_coeff_l1"]:
            sums["coeff_relative_l1"] = sums["coeff_delta_l1"] / sums["native_coeff_l1"]
        pooled.update({f"token_flip/{key}": value for key, value in sums.items()})
    names = ("system", "async_stale_system_diff")
    if sampled:
        names = tuple(
            key.split("/")[1]
            for key in metric_values
            if key.count("/") == 3 and key.endswith("/token/count") and key.startswith("r3_logprob/")
        )
        pooled.update(
            {key: sum(values) for key, values in metric_values.items() if key.startswith("r3_logprob/cross/")}
        )
        closure = metric_values.get("r3_logprob/closure_absmax")
        if closure:
            pooled["r3_logprob/closure_absmax"] = max(closure)
    for name in names:
        for level in ("token", "sequence"):
            prefix = f"r3_logprob/{name}/{level}/"
            counts = np.asarray(metric_values[prefix + "count"])
            count = counts.sum()
            pooled[prefix + "count"] = count.item()
            if name == "policy_update_ratio":
                pooled[prefix + "invalid_count"] = sum(metric_values[prefix + "invalid_count"])
                if count:
                    weights = counts[counts > 0] / count
                    for stat, power in (("mean", 1), ("rms", 2)):
                        key = prefix + f"log_{stat}_ratio"
                        if key not in metric_values:  # Older workers only reported the first moment.
                            continue
                        logs = np.asarray(metric_values[key])
                        log_stat = np.logaddexp.reduce(power * logs + np.log(weights)) / power
                        pooled[key] = log_stat
                        with np.errstate(over="ignore"):
                            pooled[prefix + stat] = np.exp(log_stat)
                    pooled[prefix + "mean_log_ratio"] = np.dot(weights, metric_values[prefix + "mean_log_ratio"])
                continue
            if count == 0:
                continue
            # Empty local groups emit only count, so the remaining lists align
            # with the positive counts even when a group is absent for a step.
            weights = counts[counts > 0] / count
            means = np.asarray(metric_values[prefix + "mean"])
            mean = np.dot(weights, means)
            variance = np.square(metric_values[prefix + "std"]) + np.square(means - mean)
            pooled.update(
                {
                    prefix + "mean": mean,
                    prefix + "std": np.sqrt(np.dot(weights, variance)),
                    prefix + "absmean": np.dot(weights, metric_values[prefix + "absmean"]),
                    prefix + "rms": np.sqrt(np.dot(weights, np.square(metric_values[prefix + "rms"]))),
                    prefix + "min": np.min(metric_values[prefix + "min"]),
                    prefix + "max": np.max(metric_values[prefix + "max"]),
                    prefix + "absmax": np.max(metric_values[prefix + "absmax"]),
                    prefix + "l1": np.sum(metric_values[prefix + "l1"]),
                    prefix + "l2": np.linalg.norm(metric_values[prefix + "l2"]),
                }
            )
    return pooled
