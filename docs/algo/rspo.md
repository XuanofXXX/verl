# Router-Shift Policy Optimization (RSPO)

RSPO stabilizes off-policy RL for Mixture-of-Experts policies by reducing the
influence of tokens whose routing probabilities changed substantially since
rollout. The implementation follows [Towards Stable and Effective
Reinforcement Learning for Mixture-of-Experts](https://arxiv.org/abs/2510.23027).

For every token and MoE layer, verl caches the old router probabilities on the
Megatron-old native top-k experts, stored separately from the rollout routes
as `old_native_experts`. During the policy update it computes the mean
absolute log-probability difference over those experts and layers. The
resulting router-shift ratio is

```text
gamma = exp(-mean_layers(mean_old_topk(abs(log r_current - log r_old))))
weight = stop_gradient(max(gamma, gamma_min))
```

The weight multiplies the policy importance ratio before the base objective's
clipping and aggregation. It does not add a router loss or freeze/replay the
current router when `router_replay.mode=disabled`.

The expert anchor is frozen during old-logprob recomputation, including when
drift metrics are disabled. Rollout experts identify the separate system
routing discrepancy; they do not select RSPO's policy-drift anchor.

## Configuration

RSPO currently uses the Megatron MoE engine with packed inputs. The rollout
backend must return routed expert indices, and old log probabilities must be
recomputed rather than using rollout-correction bypass mode.

```text
algorithm.adv_estimator=grpo \
actor_rollout_ref.rollout.enable_rollout_routing_replay=true \
actor_rollout_ref.actor.megatron.router_replay.mode=disabled \
actor_rollout_ref.actor.megatron.router_replay.rspo_enabled=true \
actor_rollout_ref.actor.megatron.router_replay.rspo_gamma_min=0.8
```

The router-shift plug-in supports these policy loss modes:

- `vanilla`: GRPO/PPO token-level clipping.
- `gspo`: sequence-level ratio and clipping.
- `geo_mean`: GMPO, the base objective used for the paper's main RSPO results.

The provided Qwen3-30B-A3B launch wrapper uses GMPO, the paper's symmetric 0.4
log-ratio bounds, native current routing, and the default `gamma_min=0.8`:

```bash
cd scripts/hope
bash qwen3_30a3b_rspo_gmpo_gsm8k.sh
```

Training logs include `actor/rspo/router_shift_ratio`,
`actor/rspo/router_shift_clipfrac`, `actor/rspo/weight_mean`, and
`actor/rspo/weight_min`.

## π_new-vs-π_old router drift log

`pinew_piold_drift_enabled` logs the paper's Eq. (5)-(7) router drift between
the updating policy (π_new) and the frozen old policy (π_old) without touching
the loss. For every response token it computes, on the old activated top-k
experts,

```text
d(i,t,ℓ) = mean_k |log r_current(e_k) - log r_old(e_k)|      (Eq. 5)
Δ(i,t)   = mean_ℓ d(i,t,ℓ)                                   (Eq. 6)
γ(i,t)   = exp(-Δ(i,t))                                      (Eq. 7)
```

It is RSPO's signal computed as a pure metric, so it can monitor router drift
in baseline / ablation runs where no loss modification is active, and it may
run alongside `rspo_enabled` (identical signal). It is mutually exclusive with
`regret_is_enabled` and `token_dropout_enabled`, which collect a different
signal through the same per-token queue and pipeline-parallel transport.

The same batch payloads as RSPO are required: old routing indices
(`router_replay.mode=R2`, or `mode=disabled` with
`rollout.enable_rollout_routing_replay=true`) and recomputed old log
probabilities (no rollout-correction `bypass_mode`).

```text
actor_rollout_ref.actor.megatron.router_replay.pinew_piold_drift_enabled=true
```

Training logs include `stability/router_drift_policy/delta_mean`,
`delta_max`, `gamma_mean`, and `gamma_min`. The values are aggregated over all
minibatch updates of a train batch: the first minibatch runs at π_θ = π_old
(Δ ≈ 0) and the drift grows over subsequent minibatches, so the reported mean
is the average within-step router drift.

The logging-only launch switch is `ENABLE_POLICY_ROUTER_DRIFT=true` in the
Hope scripts (`ENABLE_PINEW_PIOLD_DRIFT` remains a template fallback).
The underlying `pinew_piold_drift_enabled` configuration key is unchanged.
Statistics include only tokens selected by `response_mask`.
Routing reweighting already emits this metric family and does not need the
logging-only switch. Its policy gamma is `exp(-policy_beta * delta)`, whereas
logging-only gamma is `exp(-delta)`. Expert anchors and numerical probability
handling also depend on the collection path; equal metric names do not imply
identical values across different configurations.
