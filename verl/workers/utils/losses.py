# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss_espo,
    compute_policy_loss_espo_kmeans,
    compute_value_loss,
    get_policy_loss_fn,
    kl_penalty,
)
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig
from verl.workers.utils.padding import no_padding_2_padding


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


# |log IR| threshold for the per-bucket clip-rate diagnostic, ~= clip_ratio.
# Tune here if config.clip_ratio moves away from the 0.2 default.
_SHIFT_IR_CLIP_EPS = 0.2


def _shift_ir_metrics(
    shift_severity: torch.Tensor,
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    response_mask: torch.Tensor,
) -> dict[str, float]:
    """Joint per-token statistics of routing shift severity and importance ratio.

    All inputs share the same padded response layout. Aggregation follows the
    Megatron MoE tracker pattern (accumulate sums, divide here); the metric
    reducer then averages the per-micro-batch ratios, which is a good enough
    estimate for drift diagnosis.
    """
    mask = response_mask.to(torch.float32)
    log_kl = torch.clamp(log_prob - old_log_prob, min=-20.0, max=20.0)
    s = shift_severity.to(torch.float32)
    y = log_kl.abs()

    n = torch.clamp(mask.sum(), min=1.0)
    mean_s = (s * mask).sum() / n
    mean_y = (y * mask).sum() / n
    cov = (s * y * mask).sum() / n - mean_s * mean_y
    var_s = ((s * s * mask).sum() / n - mean_s * mean_s).clamp_min(0.0)
    var_y = ((y * y * mask).sum() / n - mean_y * mean_y).clamp_min(0.0)
    corr = cov / (var_s * var_y).clamp_min(1e-12).sqrt()

    metrics = {
        "shift_ir/mean_shift": mean_s.detach().item(),
        "shift_ir/mean_abs_log_ir": mean_y.detach().item(),
        "shift_ir/corr": corr.detach().item(),
    }

    # Bucket by severity: exact-match tokens, then quantiles of positive shift.
    positive = (s > 0) & response_mask.to(bool)
    if positive.any():
        s_pos = s[positive]
        q50, q90 = torch.quantile(s_pos, torch.tensor([0.5, 0.9], device=s.device))
        bucket_masks = [
            (~positive) & response_mask.to(bool),  # no shift
            positive & (s <= q50),
            positive & (s > q50) & (s <= q90),
            positive & (s > q90),
        ]
        for bucket_idx, bucket_mask in enumerate(bucket_masks):
            cnt = bucket_mask.sum()
            safe_cnt = torch.clamp(cnt, min=1.0)
            clipped = ((y > _SHIFT_IR_CLIP_EPS) & bucket_mask).sum()
            metrics[f"shift_ir/abs_log_ir_bucket{bucket_idx}"] = ((y * bucket_mask).sum() / safe_cnt).detach().item()
            metrics[f"shift_ir/clipfrac_bucket{bucket_idx}"] = (clipped / safe_cnt).detach().item()
            metrics[f"shift_ir/n_tokens_bucket{bucket_idx}"] = cnt.detach().item()
    return metrics


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    routing_regret_weights = model_output.get("routing_regret_weights", None)
    if routing_regret_weights is not None:
        # Unlike log_probs, this is already a response-only nested tensor.
        # ``to_padded_tensor`` below converts it to log_prob's padded layout.
        data["routing_regret_weights"] = routing_regret_weights
    routing_shift_severity = model_output.get("routing_shift_severity", None)
    if routing_shift_severity is not None:
        # Response-only nested tensor, same layout as routing_regret_weights.
        data["routing_shift_severity"] = routing_shift_severity
    router_shift_weights = model_output.get("router_shift_weights", None)
    router_shift_raw_ratio = model_output.get("router_shift_raw_ratio", None)
    if router_shift_weights is not None:
        data["router_shift_weights"] = router_shift_weights
    if router_shift_raw_ratio is not None:
        data["router_shift_raw_ratio"] = router_shift_raw_ratio
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    if "routing_regret_weights" in data:
        fields.append("routing_regret_weights")
    if "routing_shift_severity" in data:
        fields.append("routing_shift_severity")
    if "router_shift_weights" in data:
        fields.append("router_shift_weights")
    if "router_shift_raw_ratio" in data:
        fields.append("router_shift_raw_ratio")
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    original_data = data
    data = data.select(*fields)
    # from_jagged tensors without cached max_seqlen may pad to the total
    # packed token count. Use the policy's response layout explicitly for
    # routing signals, which are already response-only (no token shift).
    for key in ("routing_regret_weights", "routing_shift_severity", "router_shift_weights", "router_shift_raw_ratio"):
        signal = data.get(key, None)
        if signal is not None and signal.is_nested:
            data[key] = torch.nested.to_padded_tensor(signal, 0.0, output_size=log_prob.shape)
    data = data.to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)
    routing_regret_weights = data.get("routing_regret_weights", None)
    routing_shift_severity = data.get("routing_shift_severity", None)
    router_shift_weights = data.get("router_shift_weights", None)
    router_shift_raw_ratio = data.get("router_shift_raw_ratio", None)
    if routing_shift_severity is not None:
        # Shift-vs-IR joint diagnostics; computed before the loss-mode branch
        # so every policy loss variant is covered. MEAN aggregation matches the
        # per-micro-batch ratio style of pg metrics.
        metrics.update(
            Metric.from_dict(
                _shift_ir_metrics(routing_shift_severity, log_prob, old_log_prob, response_mask),
                aggregation=AggregationType.MEAN,
            )
        )

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")
    if router_shift_weights is not None:
        if router_shift_weights.shape != log_prob.shape:
            raise ValueError("Routing weights and policy log probabilities must have identical response-token shapes")
        if "espo" in loss_mode:
            raise NotImplementedError("Routing importance correction supports vanilla/gspo/geo_mean, not ESPO")

    if loss_mode == "score_centering":
        if any(value is not None for value in (rollout_is_weights, routing_regret_weights, router_shift_weights)):
            raise ValueError("Pure score centering cannot be combined with importance weights")
        correction = model_output.get("score_centering_correction")
        if correction is None:
            raise ValueError("Score centering requires sampler top-k capture and unfused Megatron logits")
        correction = no_padding_2_padding(correction, original_data)
        pg_loss = agg_loss(
            loss_mat=-advantages * (log_prob - correction),
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **config.global_batch_info,
        )
        pg_metrics = {
            "actor/score_centering_correction": masked_mean(correction.detach(), response_mask).item(),
            "actor/score_centering_abs_correction": masked_mean(correction.detach().abs(), response_mask).item(),
        }
    elif "espo" not in loss_mode:
        policy_loss_fn = get_policy_loss_fn(loss_mode)
        if routing_regret_weights is not None and loss_mode != "vanilla":
            raise NotImplementedError(
                "Routing-regret importance weights currently implement the clipped vanilla PPO objective only. "
                f"Got policy loss mode {loss_mode!r}."
            )
        if router_shift_weights is not None and loss_mode not in {"vanilla", "gspo", "geo_mean"}:
            raise NotImplementedError(
                "RSPO currently supports the GRPO, GSPO, and GMPO policy losses "
                f"(loss_mode vanilla/gspo/geo_mean); got {loss_mode!r}."
            )
        policy_loss_kwargs = dict(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=advantages,
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=config,
            rollout_is_weights=rollout_is_weights,
        )
        if routing_regret_weights is not None:
            policy_loss_kwargs["routing_regret_weights"] = routing_regret_weights
        if router_shift_weights is not None:
            policy_loss_kwargs["router_shift_weights"] = router_shift_weights
        pg_loss, pg_metrics = policy_loss_fn(**policy_loss_kwargs)
    else:
        assert entropy is not None, "ESPO loss requires entropy; enable calculate_entropy."
        if loss_mode == "espo":
            policy_loss_fn = compute_policy_loss_espo
        elif loss_mode == "espo-kmeans":
            policy_loss_fn = compute_policy_loss_espo_kmeans
        else:
            raise NotImplementedError(f"espo loss mode {loss_mode} is not implemented yet")
        pg_loss, pg_metrics = policy_loss_fn(
            entropy=entropy,
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=advantages,
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=config,
            rollout_is_weights=rollout_is_weights,
        )

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    if routing_regret_weights is not None:
        valid_weights = routing_regret_weights[response_mask]
        metrics["actor/regret_is/weight_mean"] = Metric(value=valid_weights.mean(), aggregation=AggregationType.MEAN)
        metrics["actor/regret_is/weight_min"] = Metric(value=valid_weights.min(), aggregation=AggregationType.MIN)
    if router_shift_weights is not None:
        valid_weights = router_shift_weights[response_mask]
        valid_raw = router_shift_raw_ratio[response_mask]
        metrics["actor/rspo/router_shift_ratio"] = Metric(value=valid_raw.mean(), aggregation=AggregationType.MEAN)
        metrics["actor/rspo/router_shift_clipfrac"] = Metric(
            value=(valid_raw < valid_weights).float().mean(), aggregation=AggregationType.MEAN
        )
        metrics["actor/rspo/weight_mean"] = Metric(value=valid_weights.mean(), aggregation=AggregationType.MEAN)
        metrics["actor/rspo/weight_min"] = Metric(value=valid_weights.min(), aggregation=AggregationType.MIN)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # Normalize the value loss over the global mini-batch (dp_size / batch_num_tokens /
    # global_batch_size) instead of the local micro-batch, so the accumulated critic gradient is
    # invariant to how the mini-batch is split into micro-batches (as the actor's ppo_loss does).
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]
    global_batch_size = data["global_batch_size"]

    # When the loss is normalized over the global batch, each micro-batch contributes a partial sum,
    # so the loss metric must be aggregated with SUM to reflect the global-batch mean.
    if (
        dp_size > 1
        or batch_num_tokens is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
        dp_size=dp_size,
        batch_num_tokens=batch_num_tokens,
        global_batch_size=global_batch_size,
        loss_scale_factor=config.loss_scale_factor,
    )

    metrics = {
        "critic/vf_loss": Metric(value=vf_loss, aggregation=metric_aggregation),
        "critic/vf_clipfrac": vf_clipfrac.detach().item(),
        "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
    }

    return vf_loss, metrics
