# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import inspect
import logging
import math
import types
import warnings
from contextlib import contextmanager
from enum import Enum
from functools import wraps

import torch
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig

from verl.utils.megatron.router_metrics import RouterMetricsAccumulator

try:
    from megatron.core.transformer.moe.moe_utils import (
        apply_router_token_dropping,
        compute_routing_scores_for_aux_loss,
        group_limited_topk,
    )
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
except ImportError:
    warnings.warn("NPU not support router replay for now.", stacklevel=2)
    MoEAlltoAllTokenDispatcher = None

logger = logging.getLogger(__name__)

# https://github.com/THUDM/slime/blob/main/slime/utils/routing_replay.py


class RouterReplayAction(Enum):
    RECORD = "record"
    REPLAY_FORWARD = "replay_forward"
    REPLAY_BACKWARD = "replay_backward"
    OBSERVE = "observe"


@contextmanager
def suspend_routing_observation():
    """Use native routing during checkpoint recomputation without stale observation targets.

    Pipeline forwards overwrite the per-router targets before earlier microbatches
    are recomputed. OBSERVE does not change native routing, so recomputation needs
    neither those targets nor another metric/capture pass. Preserve replay actions.
    """
    observers = [
        router for router in RouterReplay.router_instances if router.router_replay_action == RouterReplayAction.OBSERVE
    ]
    for router in observers:
        router.set_router_replay_action(None)
    try:
        yield
    finally:
        for router in observers:
            router.set_router_replay_action(RouterReplayAction.OBSERVE)


class _DriftAccumulator:
    """Per-layer route-drift counters for one comparison source.

    Each router holds two: rollout-vs-actor routing (the aggregate drift)
    and π_old-vs-π_new native routing (the policy-drift component). Both
    are fed through :meth:`record`, which compares two top-k index sets
    against the current pre-softmax router logits.
    """

    def __init__(self):
        self.layer_idx: int | None = None
        self.reset()

    def reset(self):
        """Zero the counters; ``layer_idx`` is set per micro-batch and kept."""
        self.total = 0
        self.exact_match = 0
        self.overlap_sum = 0.0
        self.topk_regret_sum = 0.0
        self.topk_regret_sq_sum = 0.0
        self.topk_regret_absmax = 0.0
        self.topk_regret_max = float("-inf")
        self.topk_regret_min = float("inf")
        self.mismatch_tokens = 0
        self.mismatch_masks: list[torch.Tensor] = []
        self.topk = 0

    def record(self, rollout_indices: torch.Tensor, actor_indices: torch.Tensor, logits: torch.Tensor):
        """Compare two top-k expert sets for this layer.

        Args:
            rollout_indices: [num_tokens, topk] expert ids from the rollout
                pass (vLLM for the aggregate accumulator, Megatron-native
                under π_old for the policy accumulator).
            actor_indices: [num_tokens, topk] expert ids Megatron chooses in
                this forward.
            logits: [num_tokens, num_experts] pre-softmax Actor router logits.
        """
        num_tokens = rollout_indices.shape[0]
        topk = rollout_indices.shape[1]
        self.topk = topk

        # Exact match: order-invariant set comparison via sorted indices.
        rollout_sorted = rollout_indices.sort(dim=1).values
        actor_sorted = actor_indices.sort(dim=1).values
        set_equal = (rollout_sorted == actor_sorted).all(dim=1)
        self.total += num_tokens
        self.exact_match += int(set_equal.sum().item())

        # Overlap: for each token, how many experts appear in both sets.
        # [num_tokens, topk, 1] == [num_tokens, 1, topk] -> any(dim=2) -> sum(dim=1)
        overlap = (rollout_indices.unsqueeze(2) == actor_indices.unsqueeze(1)).any(dim=2).sum(dim=1)
        self.overlap_sum += float(overlap.sum().item())

        # Actor-side TopK Regret. For a mismatch, A=S_mu\S_pi and
        # B=S_pi\S_mu have the same cardinality r. Record
        # (sum_B z_pi - sum_A z_pi) / r using *pre-softmax logits*.
        # Shared experts cancel, so the top-k logit-sum difference below is
        # equivalent without materializing A and B.
        mismatch = ~set_equal
        mismatch_tokens = int(mismatch.sum().item())
        # Keep the per-forward mismatch mask until the batch finishes so we
        # can determine each token's first mismatching MoE layer.
        self.mismatch_masks.append(mismatch.detach())
        if mismatch_tokens:
            logits_f = logits.float()
            regret = (logits_f.gather(1, actor_indices).sum(dim=1) - logits_f.gather(1, rollout_indices).sum(dim=1)) / (
                topk - overlap
            ).clamp_min(1)
            self.topk_regret_sum += float(regret[mismatch].sum().item())
            mismatch_regret = regret[mismatch]
            self.topk_regret_sq_sum += float(mismatch_regret.square().sum().item())
            self.topk_regret_absmax = max(self.topk_regret_absmax, float(mismatch_regret.abs().max().item()))
            self.topk_regret_max = max(self.topk_regret_max, float(mismatch_regret.max().item()))
            self.topk_regret_min = min(self.topk_regret_min, float(mismatch_regret.min().item()))
            self.mismatch_tokens += mismatch_tokens

    def stats(self) -> dict:
        """Return the accumulated counters (does not reset)."""
        return {
            "total": self.total,
            "exact_match": self.exact_match,
            "overlap_sum": self.overlap_sum,
            "topk_regret_sum": self.topk_regret_sum,
            "topk_regret_sq_sum": self.topk_regret_sq_sum,
            "topk_regret_absmax": self.topk_regret_absmax,
            "topk_regret_max": self.topk_regret_max,
            "topk_regret_min": self.topk_regret_min,
            "mismatch_tokens": self.mismatch_tokens,
            "topk": self.topk,
        }


class RouterReplay:
    """
    A class to manage the recording and replaying of MoE routing decisions.
    It holds all router instances and provides static methods to globally
    control recording and replaying.
    """

    # Static variable to hold all router instances, one per MoE layer.
    router_instances = []

    @staticmethod
    def set_replay_data(all_layers_topk_indices: list):
        """
        Distributes the topk indices for all layers to their respective RouterReplay instances.
        :param all_layers_topk_indices: A list of tensors, where each tensor contains the
                                        topk indices for a specific layer. The order
                                        must match the instantiation order of the routers.
        """
        if len(all_layers_topk_indices) != len(RouterReplay.router_instances):
            raise ValueError(
                f"The number of replay tensors ({len(all_layers_topk_indices)}) "
                f"does not match the number of router instances ({len(RouterReplay.router_instances)})."
            )
        for i, router_instance in enumerate(RouterReplay.router_instances):
            router_instance.set_target_indices(all_layers_topk_indices[i])

    @staticmethod
    def get_recorded_data() -> list:
        """
        Collects the recorded topk indices from all RouterReplay instances.
        :return: A list of tensors, each containing the recorded topk indices for a layer.
        """
        return [router.get_recorded_indices() for router in RouterReplay.router_instances]

    @staticmethod
    def clear_global_indices():
        """Clears the recorded and target topk indices in all instances."""
        for router in RouterReplay.router_instances:
            router.clear_indices()

    def __init__(self):
        """Initializes a RouterReplay instance for a specific layer."""
        self.target_topk_idx = None  # For replay
        self.target_replay_mask = None
        self.recorded_topk_idx = None  # For recording
        # Legacy RSPO stores probabilities; routing_reweight stores FP32
        # selected log-probabilities on its configured anchor instead.
        self.target_topk_probs = None  # [local_router_tokens, topk]
        self.recorded_topk_probs = None  # Probabilities captured in the old-policy pass
        self.router_replay_action = None  # Router replay action for this layer
        self.replay_backward_list = []  # List of tensors for backward pass replay
        self.replay_backward_mask_list = []
        # --- Route drift metric accumulators (REPLAY_FORWARD only) ---
        self.drift_metric_enabled = False
        # Record the native top-k of the old-logprob (rollout-weight) pass
        # as the π_old policy-drift baseline.
        self.native_baseline_capture_enabled = False
        self.regret_collection_enabled = False
        self.rspo_mode = False
        self.routing_reweight_config = None
        self.old_probs_collection_enabled = False
        # When True, the collected per-token signal is a 0/1 layer-mismatch
        # indicator (token dropout) instead of the routing regret (REIS).
        # Both modes share ``_token_regret_calls`` and the PP transport, so
        # they are mutually exclusive by config validation.
        self.token_dropout_mode = False
        # When True, collect RSPO's Eq. (5) deviation purely as a logging
        # metric (π_new vs π_old router drift). Shares ``_token_regret_calls``
        # and the PP transport with the signal modes; compatible with
        # ``rspo_mode`` (identical signal), mutually exclusive with REIS and
        # token dropout by config validation.
        self.pinew_piold_mode = False
        # One [packed_tokens] tensor per forward micro-batch.  The tensors are
        # detached: regret IS is a sample weight, not a router-logit loss.
        self._token_regret_calls: list[torch.Tensor] = []
        # Aggregate route drift (vLLM rollout vs current Megatron routing)
        # and its π_old↔π_new native-routing component (policy drift). The
        # policy accumulator is only fed when a π_old native baseline is set.
        self._drift = _DriftAccumulator()
        self._policy_drift = _DriftAccumulator()
        self._router_metrics = RouterMetricsAccumulator()
        # Megatron-native top-k under π_old, shipped through the batch as
        # ``old_native_experts`` by the old-logprob pass.
        self.native_baseline_idx: torch.Tensor | None = None
        self._drift_shape_warning_emitted = False
        self.replay_backward_mask_list = []
        RouterReplay.router_instances.append(self)

    def _record_drift(
        self,
        vllm_indices: torch.Tensor,
        native_indices: torch.Tensor,
        logits: torch.Tensor,
        baseline_indices: torch.Tensor | None = None,
        score_function: str = "softmax",
    ):
        """Compare vLLM's routing with Megatron's native top-k for this layer.

        Called during REPLAY_FORWARD/OBSERVE when ``drift_metric_enabled`` is
        True. All computations are under ``torch.no_grad()`` (caller ensures
        this). When ``baseline_indices`` is given (update passes, with the
        π_old native routing shipped through the batch), the same call also
        records the pure π_old↔π_new policy-drift component into a separate
        accumulator.

        Args:
            vllm_indices: [num_tokens, topk] expert ids from vLLM rollout.
            native_indices: [num_tokens, topk] expert ids Megatron would choose.
            logits: [num_tokens, num_experts] pre-softmax Actor router logits.
            baseline_indices: [num_tokens, topk] Megatron-native expert ids
                under π_old, aligned to the same rows as ``vllm_indices``
                (see :meth:`baseline_rows`).
            score_function: Actor router's pre-selection scoring function,
                used to evaluate the two expert sets' probability mass.
        """
        self._drift.record(vllm_indices, native_indices, logits)
        self._router_metrics.record(logits, vllm_indices, native_indices, score_function)
        if baseline_indices is None:
            return
        baseline_indices = baseline_indices.to(native_indices.device)
        if baseline_indices.shape != native_indices.shape:
            if not self._drift_shape_warning_emitted:
                logger.warning(
                    "Skipping policy-drift comparison for a router call with incompatible token layouts: "
                    "baseline=%s, native=%s.",
                    tuple(baseline_indices.shape),
                    tuple(native_indices.shape),
                )
                self._drift_shape_warning_emitted = True
            return
        self._policy_drift.record(baseline_indices, native_indices, logits)

    def baseline_rows(self, valid_replay: torch.Tensor) -> torch.Tensor | None:
        """Slice the π_old native baseline to rows with genuine rollout routes.

        ``valid_replay`` masks the full micro-batch token set the same way the
        caller slices ``vllm_indices``; the returned rows align one-to-one
        with the already-sliced comparison inputs.
        """
        if self.native_baseline_idx is None or valid_replay is None:
            return None
        return self.native_baseline_idx.to(valid_replay.device)[valid_replay]

    def get_drift_stats(self) -> dict:
        """Return this layer's accumulated drift stats and reset them."""
        stats = self._drift.stats()
        self._drift.reset()
        self._router_metrics.reset()
        return stats

    def set_target_indices(self, topk_indices: torch.Tensor, replay_mask: torch.Tensor | None = None):
        """Sets the target topk indices for replay."""
        self.target_topk_idx = topk_indices
        self.target_replay_mask = replay_mask
        self.replay_backward_list.append(topk_indices)
        self.replay_backward_mask_list.append(replay_mask)

    def set_target_probs(self, topk_probs: torch.Tensor):
        """Set old-policy probabilities on the old activated experts for RSPO."""
        self.target_topk_probs = topk_probs

    def record_probs(self, topk_probs: torch.Tensor):
        """Cache old-policy probabilities produced by the current router call."""
        self.recorded_topk_probs = topk_probs.detach()

    def set_drift_layer_idx(self, layer_idx: int):
        """Set this router's absolute Transformer layer index for diagnostics."""
        self._drift.layer_idx = layer_idx
        self._policy_drift.layer_idx = layer_idx

    def set_native_baseline_indices(self, topk_indices: torch.Tensor | None):
        """Set the Megatron-native top-k captured under π_old (or clear it)."""
        self.native_baseline_idx = topk_indices

    def get_recorded_indices(self):
        """Returns the recorded topk indices."""
        return self.recorded_topk_idx

    def record_indices(self, topk_indices: torch.Tensor):
        """Records the topk indices."""
        self.recorded_topk_idx = topk_indices

    def get_replay_topk(
        self,
        scores,
        topk,
        num_groups=None,
        group_topk=None,
        default_compute_topk=None,
        logits_for_observe=None,
        score_function="softmax",
    ):
        """Replay selected rows while keeping native routing for masked/sentinel rows."""
        action = self.router_replay_action

        def native_topk():
            return default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)

        if action == RouterReplayAction.RECORD:
            probs, indices = native_topk()
            self.record_indices(indices)
            return probs, indices

        if action in (RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.OBSERVE):
            indices = self.target_topk_idx
            replay_mask = self.target_replay_mask
            if indices is None:
                return native_topk()
        elif action == RouterReplayAction.REPLAY_BACKWARD and self.replay_backward_list:
            indices = self.replay_backward_list.pop(0)
            replay_mask = self.replay_backward_mask_list.pop(0)
        else:
            return native_topk()

        indices = indices.to(scores.device)
        compatible = indices.shape == scores.shape[:1] + (topk,)
        if replay_mask is not None:
            compatible = compatible and replay_mask.numel() == scores.shape[0]
        if not compatible:
            if action == RouterReplayAction.OBSERVE:
                # A checkpoint recomputation may have a different microbatch layout.
                if not self._drift_shape_warning_emitted:
                    logger.warning(
                        "Skipping routing observation with incompatible token layouts: targets=%s, scores=%s",
                        tuple(indices.shape),
                        tuple(scores.shape),
                    )
                    self._drift_shape_warning_emitted = True
                return native_topk()
            raise RuntimeError(
                "Router replay tensors are not aligned: "
                f"scores={tuple(scores.shape)}, targets={tuple(indices.shape)}, "
                f"mask={tuple(replay_mask.shape) if replay_mask is not None else None}"
            )

        valid_replay = (indices >= 0).all(dim=1)
        if replay_mask is not None:
            valid_replay = valid_replay & replay_mask.to(scores.device).bool().reshape(-1)
        original_forward = action in (RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.OBSERVE)
        need_native = (
            action == RouterReplayAction.OBSERVE
            or not bool(valid_replay.all())
            or (
                original_forward
                and (
                    self.drift_metric_enabled or self.regret_collection_enabled or self.native_baseline_capture_enabled
                )
            )
        )
        native_indices = None
        if need_native:
            native_probs, native_indices = native_topk()
            if original_forward and self.native_baseline_capture_enabled:
                self.record_indices(native_indices)

        if original_forward and native_indices is not None:
            logits = scores if logits_for_observe is None else logits_for_observe
            with torch.no_grad():
                if self.drift_metric_enabled and bool(valid_replay.any()):
                    self._record_drift(
                        indices[valid_replay],
                        native_indices[valid_replay],
                        logits[valid_replay],
                        baseline_indices=self.baseline_rows(valid_replay),
                        score_function=score_function,
                    )
                if self.routing_reweight_config is not None:
                    self._collect_routing_reweight(logits, indices, native_indices, valid_replay)
                elif self.regret_collection_enabled and not (self.rspo_mode or self.pinew_piold_mode):
                    self._collect_token_signal(indices, native_indices, logits, valid_replay)

        if action == RouterReplayAction.OBSERVE:
            return native_probs, native_indices
        if native_indices is not None:
            indices = torch.where(valid_replay.unsqueeze(-1), indices, native_indices)
        return scores.gather(1, indices), indices

    def clear_indices(self):
        """Clears the recorded and target topk indices."""
        self.recorded_topk_idx = None
        self.recorded_topk_probs = None
        self.target_topk_idx = None
        self.target_topk_probs = None
        self.native_baseline_idx = None
        self.target_replay_mask = None
        self.replay_backward_list = []
        self.replay_backward_mask_list = []

    def set_router_replay_action(self, router_replay_action: RouterReplayAction):
        """Sets the router replay action for this layer."""
        self.router_replay_action = router_replay_action

    def clear_router_replay_action(self):
        """Clears the router replay action for this layer."""
        self.router_replay_action = None

    @staticmethod
    def set_global_router_replay_action(router_replay_action: RouterReplayAction):
        """Sets the router replay action for all router instances."""
        for router in RouterReplay.router_instances:
            router.set_router_replay_action(router_replay_action)

    @staticmethod
    def clear_global_router_replay_action():
        """Clears the router replay action for all router instances."""
        for router in RouterReplay.router_instances:
            router.clear_router_replay_action()

    @staticmethod
    def set_drift_metric_enabled(enabled: bool):
        """Enable/disable drift metric recording on all router instances."""
        for router in RouterReplay.router_instances:
            router.drift_metric_enabled = enabled

    @staticmethod
    def set_native_baseline_capture_enabled(enabled: bool):
        """Enable/disable π_old native-routing capture on all router instances.

        Enabled only on the forward-only old-logprob pass, where the actor
        weights are identical to rollout, so the recorded native top-k is the
        π_old baseline for policy-drift measurement in update passes.
        """
        for router in RouterReplay.router_instances:
            router.native_baseline_capture_enabled = enabled

    @staticmethod
    def set_regret_collection_enabled(enabled: bool):
        """Enable collection only for the original actor forward.

        Activation recomputation invokes the patched routers again during the
        backward schedule.  Those calls must not append a second regret tensor:
        they have no corresponding PPO-loss callback and would corrupt the
        per-microbatch queue.
        """
        for router in RouterReplay.router_instances:
            router.regret_collection_enabled = enabled

    @staticmethod
    def set_token_dropout_mode(enabled: bool):
        """Switch the collected per-token signal between REIS and token dropout.

        With dropout enabled the signal appended to ``_token_regret_calls`` is
        a 0/1 per-layer mismatch indicator instead of the routing regret.
        Cross-layer summation then keeps OR semantics (any mismatching layer
        marks the token), so the downstream transport is unchanged.
        """
        for router in RouterReplay.router_instances:
            router.token_dropout_mode = enabled

    @staticmethod
    def set_rspo_mode(enabled: bool):
        """Select the paper's router-shift signal for the shared token path."""
        for router in RouterReplay.router_instances:
            router.rspo_mode = enabled

    @staticmethod
    def set_pinew_piold_mode(enabled: bool):
        """Collect the router-shift signal purely as a logging metric."""
        for router in RouterReplay.router_instances:
            router.pinew_piold_mode = enabled

    @staticmethod
    def set_old_probs_collection_enabled(enabled: bool):
        """Capture router probabilities during the frozen old-policy pass."""
        for router in RouterReplay.router_instances:
            router.old_probs_collection_enabled = enabled

    @staticmethod
    def finite_regret_or_zero(regret: torch.Tensor) -> torch.Tensor:
        """Keep non-finite router-logit gaps from poisoning the PPO loss.

        Router score functions can remain finite after saturation even when the
        corresponding pre-softmax logits contain an infinity.  The latter is
        only observed for REIS, where an ``inf - inf`` gap is undefined.  Such
        a gap carries no usable importance-sampling signal, so use the neutral
        regret (and hence weight one) for that token.
        """
        return torch.where(torch.isfinite(regret), regret, torch.zeros_like(regret))

    @staticmethod
    def pop_cross_layer_token_regret() -> torch.Tensor | None:
        """Return the summed regret of the latest *local* forward call.

        For PP > 1 the engine sends this per-stage value to the final pipeline
        stage and sums it there before computing the PPO weight.  Keeping this
        method local makes the router patch independent of Megatron's pipeline
        schedule while ensuring no stage's MoE layers are silently omitted.
        """
        regrets = [
            router._token_regret_calls.pop() for router in RouterReplay.router_instances if router._token_regret_calls
        ]
        if not regrets:
            return None
        if len({tuple(regret.shape) for regret in regrets}) != 1:
            raise RuntimeError("Routing-regret tensors from MoE layers have incompatible packed-token layouts.")
        return torch.stack(regrets).sum(dim=0)

    def _collect_token_signal(
        self,
        replay_indices: torch.Tensor,
        native_top_indices: torch.Tensor,
        logits: torch.Tensor,
        valid_replay: torch.Tensor,
    ) -> torch.Tensor:
        """Build and append this layer's per-token signal for the PPO weight.

        Shared by the OBSERVE and REPLAY_FORWARD collection blocks.  The
        signal is a detached ``[num_tokens]`` float tensor: the routing regret
        ``|native logit-sum - rollout logit-sum|`` for REIS, or a 0/1
        layer-mismatch indicator (exact top-k set compare, as in
        ``_record_drift``) for token dropout.  Sentinel/fallback rows stay at
        zero so tokens without a rollout route are never dropped.
        """
        signal = torch.zeros(replay_indices.shape[0], dtype=torch.float32, device=replay_indices.device)
        if not bool(valid_replay.any()):
            self._token_regret_calls.append(signal)
            return signal
        if self.token_dropout_mode:
            vllm_sorted = replay_indices[valid_replay].sort(dim=1).values
            native_sorted = native_top_indices[valid_replay].sort(dim=1).values
            signal[valid_replay] = (~((vllm_sorted == native_sorted).all(dim=1))).float()
        else:
            logits_f = logits[valid_replay].float()
            native_sum = logits_f.gather(1, native_top_indices[valid_replay]).sum(dim=1)
            rollout_sum = logits_f.gather(1, replay_indices[valid_replay]).sum(dim=1)
            signal[valid_replay] = RouterReplay.finite_regret_or_zero((native_sum - rollout_sum).abs())
        self._token_regret_calls.append(signal)
        return signal

    @torch.no_grad()
    def _collect_routing_reweight(self, logits, rollout_indices, native_indices, valid):
        """Reuse RSPO's old-reference cache and per-token update transport.

        During capture the temporary [tokens, topk + 1] payload contains
        selected FP32 log probabilities and one system regret per layer.
        The engine reduces the last column to [tokens] after PP/CP gathering.
        Update only reads that frozen system cache; it never recomputes it.
        """
        config = self.routing_reweight_config
        policy = config.mode in {"policy", "combined"}
        if self.old_probs_collection_enabled:
            anchor = native_indices if config.policy_anchor == "megatron_old" else rollout_indices
            selected = torch.zeros_like(rollout_indices, dtype=torch.float32)
            if policy:
                selected[valid] = selected_router_log_probs(logits[valid], anchor[valid])
            system = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
            if config.mode in {"system", "combined"}:
                system[valid] = compute_system_routing_delta(
                    logits[valid], native_indices[valid], rollout_indices[valid]
                )
            self.record_probs(torch.cat((selected, system[:, None]), dim=-1))
        elif self.regret_collection_enabled:
            signal = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
            if policy:
                anchor = self.native_baseline_idx if config.policy_anchor == "megatron_old" else rollout_indices
                if anchor is None or anchor.shape != rollout_indices.shape:
                    raise RuntimeError("Routing policy anchor token/top-k layout does not match rollout routes")
                old = self.target_topk_probs
                if old is None or old.shape != rollout_indices.shape:
                    raise RuntimeError("Routing old log-probability token/top-k layout does not match routes")
                current = selected_router_log_probs(logits[valid], anchor.to(logits.device)[valid])
                signal[valid] = (current - old.to(logits.device).float()[valid]).abs().mean(-1)
            self._token_regret_calls.append(signal.detach())

    def _collect_rspo_signal(
        self,
        current_topk_probs: torch.Tensor,
        valid_replay: torch.Tensor,
    ) -> torch.Tensor:
        """Collect the layer-wise RSPO deviation from Eq. (5).

        ``current_topk_probs`` and ``target_topk_probs`` contain probabilities
        for the same old activated experts. The mean over experts is detached
        here; the engine later averages the summed signal over MoE layers and
        applies ``exp(-delta)`` plus the configured floor.
        """
        signal = torch.zeros(current_topk_probs.shape[0], dtype=torch.float32, device=current_topk_probs.device)
        old_topk_probs = self.target_topk_probs
        if old_topk_probs is None:
            raise RuntimeError("RSPO requires old-policy router probabilities from compute_log_prob.")
        old_topk_probs = old_topk_probs.to(device=current_topk_probs.device, dtype=torch.float32)
        if old_topk_probs.shape != current_topk_probs.shape:
            raise RuntimeError(
                "RSPO old/current router probability layouts differ: "
                f"old={tuple(old_topk_probs.shape)}, current={tuple(current_topk_probs.shape)}."
            )
        if bool(valid_replay.any()):
            eps = torch.finfo(torch.float32).tiny
            current_log = current_topk_probs[valid_replay].float().clamp_min(eps).log()
            old_log = old_topk_probs[valid_replay].clamp_min(eps).log()
            deviation = (current_log - old_log).abs().mean(dim=-1)
            signal[valid_replay] = RouterReplay.finite_regret_or_zero(deviation)
        signal = signal.detach()
        self._token_regret_calls.append(signal)
        return signal

    @staticmethod
    def _aggregate_drift(acc_attr: str) -> dict:
        """Aggregate one drift accumulator across all router instances.

        Returns raw aggregate counters, including TopK-Regret, First
        Mismatch Layer counters, and per-layer severity counters
        (``per_layer``, keyed by absolute Transformer layer index). Does NOT
        reset the per-instance stats (call :meth:`clear_global_drift_stats`
        separately).
        """
        total = 0
        exact_match = 0
        overlap_sum = 0.0
        topk_regret_sum = 0.0
        topk_regret_sq_sum = 0.0
        topk_regret_absmax = 0.0
        topk_regret_max = float("-inf")
        topk_regret_min = float("inf")
        mismatch_tokens = 0
        topk = 0
        first_mismatch_layer_sum = 0
        first_mismatch_tokens = 0
        first_mismatch_layer_counts: dict[int, int] = {}
        for router in RouterReplay.router_instances:
            acc = getattr(router, acc_attr)
            total += acc.total
            exact_match += acc.exact_match
            overlap_sum += acc.overlap_sum
            topk_regret_sum += acc.topk_regret_sum
            topk_regret_sq_sum += acc.topk_regret_sq_sum
            topk_regret_absmax = max(topk_regret_absmax, acc.topk_regret_absmax)
            topk_regret_max = max(topk_regret_max, acc.topk_regret_max)
            topk_regret_min = min(topk_regret_min, acc.topk_regret_min)
            mismatch_tokens += acc.mismatch_tokens
            topk = acc.topk or topk

        # Calls are appended in forward order for every local layer. For each
        # packed token, take the lowest Transformer layer that disagreed.
        # This is the exact First Mismatch Layer when all MoE layers reside on
        # the same pipeline stage (the normal PP=1 diagnostic configuration).
        # With PP>1, route replay diagnostics are still collected per stage;
        # the global PP reduction below does not retain token identities.
        routers_with_masks = [
            router for router in RouterReplay.router_instances if getattr(router, acc_attr).mismatch_masks
        ]
        if routers_with_masks and all(getattr(router, acc_attr).layer_idx is not None for router in routers_with_masks):
            num_calls = min(len(getattr(router, acc_attr).mismatch_masks) for router in routers_with_masks)
            for call_idx in range(num_calls):
                masks = [getattr(router, acc_attr).mismatch_masks[call_idx] for router in routers_with_masks]
                if len({tuple(mask.shape) for mask in masks}) != 1:
                    continue
                first = torch.full_like(masks[0], fill_value=2**31 - 1, dtype=torch.int64)
                for router, mismatch_mask in zip(routers_with_masks, masks, strict=True):
                    layer_idx = torch.full_like(first, getattr(router, acc_attr).layer_idx)
                    first = torch.where(mismatch_mask, torch.minimum(first, layer_idx), first)
                valid_first = first < 2**31 - 1
                first_mismatch_tokens += int(valid_first.sum().item())
                first_mismatch_layer_sum += int(first[valid_first].sum().item())
                for layer_idx, count in zip(*torch.unique(first[valid_first], return_counts=True), strict=True):
                    layer_idx = int(layer_idx.item())
                    first_mismatch_layer_counts[layer_idx] = first_mismatch_layer_counts.get(layer_idx, 0) + int(
                        count.item()
                    )

        # Per-layer severity: every router instance is a single Transformer
        # layer, so the same counters can be grouped by absolute layer index.
        # Unlike the first-mismatch distribution, these are exact under PP>1
        # (each layer is counted only on its own pipeline stage).
        per_layer: dict[int, dict[str, float]] = {}
        for router in RouterReplay.router_instances:
            acc = getattr(router, acc_attr)
            layer_idx = acc.layer_idx
            if layer_idx is None:
                continue
            layer_stats = per_layer.setdefault(
                layer_idx,
                {
                    "total": 0,
                    "exact_match": 0,
                    "overlap_sum": 0.0,
                    "mismatch_tokens": 0,
                    "topk_regret_sum": 0.0,
                },
            )
            layer_stats["total"] += acc.total
            layer_stats["exact_match"] += acc.exact_match
            layer_stats["overlap_sum"] += acc.overlap_sum
            layer_stats["mismatch_tokens"] += acc.mismatch_tokens
            layer_stats["topk_regret_sum"] += acc.topk_regret_sum
        return {
            "total": total,
            "exact_match": exact_match,
            "overlap_sum": overlap_sum,
            "topk_regret_sum": topk_regret_sum,
            "topk_regret_sq_sum": topk_regret_sq_sum,
            "topk_regret_absmax": topk_regret_absmax,
            "topk_regret_max": topk_regret_max,
            "topk_regret_min": topk_regret_min,
            "mismatch_tokens": mismatch_tokens,
            "first_mismatch_layer_sum": first_mismatch_layer_sum,
            "first_mismatch_tokens": first_mismatch_tokens,
            "first_mismatch_layer_counts": first_mismatch_layer_counts,
            "per_layer": per_layer,
            "topk": topk,
        }

    @staticmethod
    def get_global_drift_stats() -> dict:
        """Aggregate rollout↔Actor route drift across all router instances."""
        return RouterReplay._aggregate_drift("_drift")

    @staticmethod
    def get_global_policy_drift_stats() -> dict:
        """Aggregate π_old↔π_new native-routing drift across all router instances."""
        return RouterReplay._aggregate_drift("_policy_drift")

    @staticmethod
    def get_global_router_stats(num_layers, *, device, dtype):
        """Pack mergeable local logit diagnostics in aggregate/per-layer rows."""
        state = RouterMetricsAccumulator.empty_state(num_layers, device=device, dtype=dtype)
        for router in RouterReplay.router_instances:
            local = router._router_metrics.state
            if local is not None:
                state[0] += local
                layer_idx = router._drift.layer_idx
                if layer_idx is not None:
                    state[layer_idx + 1] += local
        return state

    @staticmethod
    def clear_global_drift_stats():
        """Reset drift accumulators on all router instances."""
        for router in RouterReplay.router_instances:
            router._drift.reset()
            router._policy_drift.reset()
            router._router_metrics.reset()
            router._token_regret_calls = []


def _router_probs_on_indices(logits: torch.Tensor, indices: torch.Tensor, score_function: str) -> torch.Tensor:
    """Evaluate router probabilities on a fixed set of expert indices.

    RSPO conditions on the old activated experts, but its ``r_phi(e|c)`` is
    the pre-top-k router probability rather than the dispatcher's renormalized
    mixture weight. This distinction is essential for top-1 routers, whose
    post-selection mixture weight is always one and would erase all shift.
    """
    if score_function == "softmax":
        full_probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    elif score_function == "sigmoid":
        # Qwen3/DeepSeek routers expose independent sigmoid scores rather than
        # a categorical softmax. These bounded scores are the model's native
        # probability-like router signal and are what RSPO compares.
        full_probs = torch.sigmoid(logits.float())
    else:
        raise ValueError(f"Invalid score_function: {score_function}")
    return full_probs.gather(1, indices)


def selected_router_log_probs(logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """FP32 full-softmax log probabilities on fixed expert IDs: [tokens, topk]."""
    if logits.ndim != 2 or indices.ndim != 2 or logits.shape[0] != indices.shape[0]:
        raise ValueError("Router logits and selected experts must have matching token counts")
    return torch.log_softmax(logits.float(), dim=-1).gather(1, indices.long()).detach()


def compute_system_routing_delta(logits, native_indices, rollout_indices):
    """Old-policy mean-logit regret, [tokens]; expert ordering is irrelevant."""
    if native_indices.shape != rollout_indices.shape or native_indices.ndim != 2:
        raise ValueError("Native and rollout routes must have matching [tokens, topk] shapes")
    if logits.ndim != 2 or logits.shape[0] != native_indices.shape[0] or native_indices.shape[1] == 0:
        raise ValueError("System regret requires matching token counts and nonempty top-k")
    z = logits.float()
    return (
        (z.gather(1, native_indices.long()).mean(-1) - z.gather(1, rollout_indices.long()).mean(-1))
        .clamp_min(0)
        .detach()
    )


def compute_routing_reweight(system_delta, policy_delta, config):
    """Return total exponent, raw gamma, effective gamma (all [response_tokens]).

    Coefficients occur exactly once. The optional floor applies only to the
    policy factor, including in combined mode; raw diagnostics stay unfloored.
    """
    if system_delta.shape != policy_delta.shape:
        raise ValueError("System and policy routing deltas must have identical token shapes")
    system = torch.zeros_like(system_delta, dtype=torch.float32)
    policy = torch.zeros_like(policy_delta, dtype=torch.float32)
    if config.active and config.mode in {"system", "combined"} and config.system_alpha:
        system = system_delta.float().detach() * config.system_alpha
    if config.active and config.mode in {"policy", "combined"} and config.policy_beta:
        policy = policy_delta.float().detach() * config.policy_beta
    delta = system + policy
    raw = torch.nan_to_num(torch.exp(-delta), nan=1.0, posinf=1.0, neginf=0.0).detach()
    if config.gamma_min is not None:
        policy = policy.clamp_max(-math.log(config.gamma_min))
    effective = torch.nan_to_num(torch.exp(-system - policy), nan=1.0, posinf=1.0, neginf=0.0).detach()
    return delta.detach(), raw, effective


def compute_rspo_weights(
    layer_deviation_sum: torch.Tensor,
    num_moe_layers: int,
    gamma_min: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply RSPO Eqs. (6)-(9) to a per-token sum of layer deviations.

    Returns ``(delta, raw_gamma, processed_gamma)``. All three tensors are
    detached because router shift adjusts the importance ratio rather than
    defining a differentiable auxiliary router objective.
    """
    if num_moe_layers <= 0:
        raise ValueError(f"RSPO requires at least one MoE layer, got {num_moe_layers}.")
    if not 0.0 < gamma_min <= 1.0:
        raise ValueError(f"RSPO gamma_min must be within (0.0, 1.0], got {gamma_min}.")

    delta = (layer_deviation_sum.float() / num_moe_layers).detach()
    raw_gamma = torch.exp(-delta)
    raw_gamma = torch.nan_to_num(raw_gamma, nan=1.0, posinf=1.0, neginf=0.0).detach()
    processed_gamma = raw_gamma.clamp_min(gamma_min).detach()
    return delta, raw_gamma, processed_gamma


def _patched_topk_routing_with_score_function(
    logits: torch.Tensor,
    topk: int,
    use_pre_softmax: bool,
    num_groups: int,
    group_topk: int,
    score_function: str,
    expert_bias: torch.Tensor,
    fused: bool,
    router_replay: RouterReplay,
    scaling_factor: float,
):
    """
    Patched version of topk_routing_with_score_function that supports router replay.
    """
    num_tokens, num_experts = logits.shape

    def _compute_topk(scores, topk, num_groups=None, group_topk=None):
        if group_topk:
            return group_limited_topk(
                scores=scores,
                topk=topk,
                num_tokens=num_tokens,
                num_experts=num_experts,
                num_groups=num_groups,
                group_topk=group_topk,
            )
        else:
            return torch.topk(scores, k=topk, dim=1)

    def compute_topk(scores, topk, num_groups=None, group_topk=None):
        if router_replay is None:
            return _compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
        return router_replay.get_replay_topk(
            scores,
            topk,
            num_groups=num_groups,
            group_topk=group_topk,
            default_compute_topk=_compute_topk,
            logits_for_observe=logits,
            score_function=score_function,
        )

    if score_function == "softmax":
        if use_pre_softmax:
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            probs, top_indices = compute_topk(scores, topk, num_groups, group_topk)
        else:
            scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).type_as(logits)
    elif score_function == "sigmoid":
        scores = torch.sigmoid(logits.float()).type_as(logits)
        if expert_bias is not None:
            scores_for_routing = scores + expert_bias
            _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
            scores = torch.gather(scores, dim=1, index=top_indices).type_as(logits)
        else:
            scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    else:
        raise ValueError(f"Invalid score_function: {score_function}")

    if scaling_factor:
        probs = probs * scaling_factor

    routing_action = router_replay.router_replay_action if router_replay is not None else None
    if router_replay is not None and routing_action in (
        RouterReplayAction.REPLAY_FORWARD,
        RouterReplayAction.OBSERVE,
        RouterReplayAction.RECORD,
    ):
        # The capture only serves the old-probs cache and the RSPO/PINEW
        # signals, and both are disabled outside the original forward calls.
        # Activation recomputation re-invokes the router during the backward
        # schedule, where target_topk_idx may already hold a later
        # micro-batch's replay data (1F1B + dynamic BSZ packs a different
        # token count per micro-batch).  Skip the stale call instead of
        # crashing; the aligned forward pass has already done the capture.
        capture_needed = router_replay.routing_reweight_config is None and (
            router_replay.old_probs_collection_enabled
            or (router_replay.regret_collection_enabled and (router_replay.rspo_mode or router_replay.pinew_piold_mode))
        )
        if capture_needed:
            # RSPO compares Megatron-old/new on the frozen Megatron-old
            # experts. target_topk_idx remains the independent rollout route
            # used for replay/system drift; it must not select this anchor.
            fixed_indices = (
                router_replay.recorded_topk_idx
                if router_replay.old_probs_collection_enabled
                else router_replay.native_baseline_idx
            )
            if fixed_indices is None:
                raise RuntimeError("RSPO requires frozen Megatron-old expert indices from compute_log_prob.")
            fixed_indices = fixed_indices.to(logits.device)
            valid_fixed = (fixed_indices >= 0).all(dim=1)
            if router_replay.target_replay_mask is not None and routing_action != RouterReplayAction.RECORD:
                valid_fixed = valid_fixed & router_replay.target_replay_mask.to(logits.device).bool().reshape(-1)
            if fixed_indices.shape != logits.shape[:1] + (topk,):
                raise RuntimeError(
                    "Router probability capture token layout does not match the Megatron forward: "
                    f"indices={tuple(fixed_indices.shape)}, expected={tuple(logits.shape[:1] + (topk,))}."
                )
            if routing_action != RouterReplayAction.RECORD:
                if router_replay.target_topk_idx is None:
                    raise RuntimeError("RSPO requires aligned routed_experts for the original forward.")
                valid_fixed = valid_fixed & (router_replay.target_topk_idx.to(logits.device) >= 0).all(dim=1)
            fixed_probs = torch.ones(fixed_indices.shape, dtype=torch.float32, device=logits.device)
            if bool(valid_fixed.any()):
                fixed_probs[valid_fixed] = _router_probs_on_indices(
                    logits[valid_fixed], fixed_indices[valid_fixed], score_function
                )
            if router_replay.old_probs_collection_enabled:
                # Match the actor parameter precision to keep the cache at the
                # paper's FP16/BF16-scale memory footprint; comparison is promoted
                # back to FP32 in ``_collect_rspo_signal``.
                router_replay.record_probs(fixed_probs.to(logits.dtype))
            if router_replay.regret_collection_enabled and (router_replay.rspo_mode or router_replay.pinew_piold_mode):
                router_replay._collect_rspo_signal(fixed_probs, valid_fixed)

    if torch.are_deterministic_algorithms_enabled():
        # build [num_tokens, num_experts] from [num_tokens, topk]
        routing_probs = torch.zeros_like(logits)
        rows = torch.arange(num_tokens, device=logits.device).unsqueeze(1)
        routing_probs.index_put_((rows, top_indices), probs, accumulate=False)

        routing_map = torch.zeros_like(logits, dtype=logits.dtype)
        routing_map.index_put_((rows, top_indices), torch.ones_like(probs, dtype=routing_map.dtype), accumulate=False)
        routing_map = routing_map.bool()
    else:
        # TODO Try using element-wise operations instead of scatter?
        routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
        routing_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()

    return routing_probs, routing_map


def _get_aux_loss_coeff(_self, aux_loss_type: str) -> float:
    """Return the aux loss coeff for the given auxiliary loss type.
    If the auxiliary loss type is not found, return 0.0.
    """
    if isinstance(_self.routing_type, str):
        if _self.routing_type == aux_loss_type:
            return _self.config.moe_aux_loss_coeff
    if isinstance(_self.routing_type, list):
        try:
            idx = _self.routing_type.index(aux_loss_type)
            return _self.config.moe_aux_loss_coeff[idx]
        except (ValueError, IndexError):
            return 0.0
    return 0.0


def _is_aux_loss_enabled(_self) -> bool:
    """Check if the auxiliary loss is enabled."""
    for aux_loss_type in [
        "aux_loss",
        "seq_aux_loss",
        "global_aux_loss",
        "sym_kl_aux_loss",
        "global_sym_kl_aux_loss",
    ]:
        if _get_aux_loss_coeff(_self, aux_loss_type) > 0:
            return True
    return False


def patched_routing(self, logits: torch.Tensor, *args, **kwargs):
    """Top-k routing function

    Args:
        logits (torch.Tensor): Logits tensor after gating.

    Returns:
        probs (torch.Tensor): The probabilities of token to experts assignment.
        routing_map (torch.Tensor): The mapping of token to experts assignment,
            with shape [num_tokens, num_experts].
    """
    seq_length, bsz = logits.shape[:2]
    logits = logits.view(-1, self.config.num_moe_experts)

    # Apply Z-Loss
    logits = self.apply_z_loss(logits)

    # Megatron versions before 0.14.0 do not have 'moe_router_fusion' in TransformerConfig.
    # We use getattr with a default value of False to ensure compatibility across different
    # versions of Megatron-LM and MindSpeed.
    moe_router_fusion = getattr(self.config, "moe_router_fusion", False)

    # Calculate probs and routing_map for token dispatching
    if self.routing_type == "sinkhorn":
        probs, routing_map = self.sinkhorn_load_balancing(logits)
    else:
        probs, routing_map = _patched_topk_routing_with_score_function(
            logits=logits,
            topk=self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
            fused=moe_router_fusion,
            router_replay=getattr(self, "router_replay", None),
        )

    # Apply token dropping to probs and routing_map.
    if self.config.moe_expert_capacity_factor is not None:
        probs, routing_map = apply_router_token_dropping(
            probs,
            routing_map,
            router_topk=self.topk,
            capacity_factor=self.config.moe_expert_capacity_factor,
            drop_policy=self.config.moe_token_drop_policy,
            pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
        )

    if not hasattr(self, "is_aux_loss_enabled"):
        self.is_aux_loss_enabled = types.MethodType(_is_aux_loss_enabled, self)
    # Apply each aux loss type and attach aux loss autograd function to probs
    if self.training and torch.is_grad_enabled() and self.is_aux_loss_enabled():
        # Calculate scores and routing_map for aux loss
        routing_map_for_aux_loss, scores_for_aux_loss = compute_routing_scores_for_aux_loss(
            logits, self.topk, self.score_function, fused=self.config.moe_router_fusion
        )
        probs = self._apply_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)
        probs = self._apply_seq_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss, seq_length, bsz)
        probs = self._apply_global_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)
        # Symmetric-KL gradient-proxy load-balancing losses (YuLan mcore extension).
        # NOTE: _apply_global_sym_kl_aux_loss reuses the global_tokens_per_expert tracker
        # updated by _apply_global_aux_loss when both are enabled, so it must run after it.
        probs = self._apply_sym_kl_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)
        probs = self._apply_global_sym_kl_aux_loss(probs, scores_for_aux_loss, routing_map_for_aux_loss)

    # Update expert bias and tokens_per_expert
    # Prevent extra local tokens accumulation on evaluation or activation recomputation
    if self.enable_expert_bias and torch.is_grad_enabled():
        with torch.no_grad():
            self.local_tokens_per_expert += routing_map.sum(dim=0)

    return probs, routing_map


def apply_router_replay_patch():
    """
    Applies the monkey patch for MoE Router Replay functionality.
    This patch dynamically adds the 'enable_routing_replay' attribute to TransformerConfig
    and modifies the TopKRouter to support recording and replaying of routing decisions.
    """
    print("Applying Router Replay Patch...")
    # Clear router instances to avoid state leakage between model initializations.
    RouterReplay.router_instances.clear()

    def _router_replay_enabled(config):
        return getattr(config, "enable_routing_replay", False) or getattr(config, "moe_enable_routing_replay", False)

    # Duplicate replayed routes collapse in routing_map, so the dispatcher must
    # use the number of set entries instead of assuming num_tokens * topk.
    if MoEAlltoAllTokenDispatcher is not None and not hasattr(MoEAlltoAllTokenDispatcher, "_preprocess_patched"):
        original_preprocess = MoEAlltoAllTokenDispatcher.preprocess

        def patched_preprocess(self, routing_map):
            result = original_preprocess(self, routing_map)
            if (
                _router_replay_enabled(self.config)
                and not self.drop_and_pad
                and self.config.moe_expert_capacity_factor is None
                and not (
                    getattr(self.config, "moe_router_padding_for_quantization", None)
                    or getattr(self.config, "moe_router_padding_for_fp8", None)
                )
            ):
                self.num_out_tokens = int(routing_map.sum().item())
            return result

        MoEAlltoAllTokenDispatcher.preprocess = patched_preprocess
        MoEAlltoAllTokenDispatcher._preprocess_patched = True

    # Keep native routing (padding masks, aux loss and hash layers), but use
    # verl's top-k path for its replay controllers. Native fused top-k returns
    # before invoking replay; its unfused path also omits verl's probability
    # capture and policy-drift observations.
    if hasattr(TopKRouter, "_hash_routing") and "input_ids" in inspect.signature(TopKRouter.routing).parameters:
        if hasattr(TopKRouter, "_router_replay_patched"):
            return
        from megatron.core.transformer.moe import router as router_module

        original_topk = router_module.topk_routing_with_score_function
        topk_signature = inspect.signature(original_topk)

        @wraps(original_topk)
        def topk_with_verl_replay(*args, **kwargs):
            bound = topk_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if not isinstance(bound.arguments.get("router_replay"), RouterReplay):
                return original_topk(*args, **kwargs)
            if bound.arguments.pop("dense_output", False):
                raise NotImplementedError("verl router replay requires the training router's sparse output")
            return _patched_topk_routing_with_score_function(**bound.arguments)

        original_hash_routing = TopKRouter._hash_routing

        @wraps(original_hash_routing)
        def hash_routing_with_recording(self, logits, input_ids):
            output = original_hash_routing(self, logits, input_ids)
            if self.router_replay is not None and self.router_replay.router_replay_action == RouterReplayAction.RECORD:
                indices = self.tid2eid[input_ids.T.reshape(-1)].long()
                if self.config.moe_router_force_load_balancing or self.config.moe_router_force_biased is not None:
                    _, indices = torch.topk(logits, k=self.topk, dim=1)
                self.router_replay.record_indices(indices)
            return output

        router_module.RouterReplay = RouterReplay
        router_module.topk_routing_with_score_function = topk_with_verl_replay
        TopKRouter._hash_routing = hash_routing_with_recording
        TopKRouter._router_replay_patched = True
        return

    # Step 1: Patch TransformerConfig to include the feature flag

    try:
        sig = inspect.signature(TransformerConfig.__init__)
        native_params = sig.parameters
        params = list(sig.parameters.values())
    except Exception:
        sig = None
        native_params = {}
        params = []

    ext_attrs = ["enable_routing_replay"]

    # Update __signature__ to prevent NPU/MindSpeed wrappers from filtering out or blocking custom parameters.
    for attr in ext_attrs:
        if attr not in native_params:
            if sig:
                new_param = inspect.Parameter(attr, inspect.Parameter.KEYWORD_ONLY, default=False)
                if params and params[-1].kind == inspect.Parameter.VAR_KEYWORD:
                    params.insert(-1, new_param)
                else:
                    params.append(new_param)

    if sig:
        try:
            TransformerConfig.__init__.__signature__ = sig.replace(parameters=params)
        except Exception as e:
            print(f"Failed to update signature metadata: {e}")

    if not hasattr(TransformerConfig, "_verl_router_patched"):
        # Store original __init__ method
        original_tf_config_init = TransformerConfig.__init__

        # Define new __init__ method that safely handles enable_routing_replay parameter
        @wraps(original_tf_config_init)
        def patched_tf_config_init(self, *args, **kwargs):
            # Simple solution: remove the unknown parameter before calling original constructor
            enable_routing_replay = kwargs.get("enable_routing_replay", False)
            if "enable_routing_replay" not in native_params:
                enable_routing_replay = kwargs.pop("enable_routing_replay", False)

            # Call original constructor with remaining kwargs
            original_tf_config_init(self, *args, **kwargs)

            # Set the instance attribute
            self.enable_routing_replay = enable_routing_replay

        # Apply the patch
        TransformerConfig.__init__ = patched_tf_config_init
        TransformerConfig._verl_router_patched = True

    # Step 2: Patch TopKRouter only once to ensure idempotency.
    if hasattr(TopKRouter, "_router_replay_patched"):
        return

    original_init = TopKRouter.__init__

    # Step 3: Define the new __init__ method
    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.router_replay = None
        if _router_replay_enabled(self.config):
            self.router_replay = RouterReplay()

    # Step 4: Apply the patches
    TopKRouter.__init__ = patched_init
    TopKRouter.routing = patched_routing
    TopKRouter._router_replay_patched = True
