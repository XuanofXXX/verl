# R3 log-probability decomposition

For Megatron R3, enable the diagnostic with

```bash
actor_rollout_ref.actor.megatron.router_replay.mode=R3 \
actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=1 \
actor_rollout_ref.rollout.enable_rollout_routing_replay=true \
actor_rollout_ref.rollout.calculate_log_probs=true \
algorithm.rollout_correction.bypass_mode=false
```

The interval defaults to zero. A positive interval selects every Nth trainer step.
V1 samples complete rollout sessions before the extra native forward. Each
optimizer mini-batch scores its sampled rows at the weights about to be used
by the normal R3 training forward. This also applies to later PPO epochs.
The DataProto trainer observes all rows and uses the same pre-update worker metrics.

| Value | V1 source |
| --- | --- |
| `training` (a) | Actual training forward at this optimizer update, identical to b under full R3 |
| `replay` (b) | Sampled-token log probability from the actual R3 training forward |
| `old` (c) | Existing frozen `old_log_probs` on rollout routes |
| `rollout` (d) | Existing `rollout_log_probs` |

V1 Megatron also supports native and R2.5 training routes. In both cases a comes from the actual training route.
Keep `router_replay.mode=disabled` and enable the interval, rollout route capture,
and rollout log probabilities with bypass disabled. The native training forward
provides a. Two additional full-batch inference passes provide b on the current
weights and c on the frozen old weights. The training loss still receives its
original training-route old log probabilities, importance weights or score-centering
inputs. DP ownership and training row order stay unchanged. The sample fraction
controls the reported routing, routing_old, parameter, total and cross terms in this mode.
Use the interval to reduce the cost of the full-batch passes.

With full R3, V1 supports `bypass_mode=true`. PPO keeps rollout scores d as its
denominator. On observed steps one full replay pass per local batch at the sync
boundary provides c in `r3_old_replay_log_probs`. For diagnostics f = c and a = b.
Both routing terms are zero. The policy update equals the parameter term.
The sampled native probe measures `native_minus_replay` at the current weights.

V1 native routing also supports bypass PPO. Its loss always uses rollout scores d
as the denominator. The sampled `total` measures a − d. For policy comparisons,
f below is the diagnostic native score at the start of the sync cycle. On observed
steps the Actor scores all rows on native and replay routes at that boundary,
storing only response scores in TransferQueue. Each observed optimizer update
also needs one current replay pass. Separate async uses CPU snapshots to restore
the cycle boundary temporarily on later local steps. Use the interval to limit
these costs. The TIS token-flip diagnostic does not apply to bypass PPO.

All supported modes log `r3_logprob/policy_update_log_ratio` as the signed new-minus-old training log
probability difference on the same sessions and tokens as `parameter`. Compare their
token RMS directly. Both are zero for unchanged scores. Sequence summaries sum the
signed differences within each response first. The full-batch log difference remains
available under `staleness_log_diff`.

On each sampled token, let f be the actual training old log probability and c the
strict rollout-route old log probability. The old routing term is f − c, so
`policy_update_log_ratio = routing + parameter - routing_old` before aggregation.
Full R3 uses the same old score twice, giving zero for `routing_old`. Native and
R2.5 reuse `r3_old_replay_log_probs` and `old_log_probs` without another forward.
Apply this identity before computing RMS.

For historical runs, map `staleness_ratio` to `policy_update_ratio` and sampled
`staleness_diff` (also called `staleness_log_diff_sampled`) to `policy_update_log_ratio`.
Earlier runs that used `staleness_diff` for full-batch probability ratios should
be compared with `policy_update_ratio`.

Each mode also logs `r3_logprob/policy_update_ratio/token/mean`, the arithmetic mean of
the actual training token probability divided by the probability from the actual PPO old forward. Both
scores come from ordinary training inputs or outputs. The diagnostic covers all valid
response tokens on every observed update, including unsampled rows and tokens with zero
IS weight. `sequence/mean` first multiplies the valid token ratios within each response.
Both levels expose `mean_log_ratio` and `log_mean_ratio` separately, and pool shards by
their finite counts. A nonfinite log ratio excludes that token and its sequence from
their respective means. Full R3 uses its replayed old score for this denominator, so the sampled policy update log ratio equals the parameter term.

Under `r3_logprob/policy_update_ratio`, `rms` is the RMS of the probability ratio
(1 for identical scores). `log_rms_ratio` keeps its logarithm for long sequences.

V1 defaults to `trainer.v1.logprob_decomposition_sample_fraction=0.125`.
The hope template accepts `LOGPROB_DECOMPOSITION_SAMPLE_FRACTION` in (0, 1].
At 36 prompts and 16 completed sessions per prompt this selects 72 of 576
sessions, including every output row of each selected session. Padding for
parallel inference is excluded from statistics.

For the V1 Actor communication path, CPU timings and regression checks, see
the [implementation notes in Chinese](r3_logprob_decomposition_zh.md#actor-通信与统计开销).

V1 records replay residuals on all valid response tokens on every measured
training exposure. The version-filtered system terms count each row once per
local batch, even with multiple PPO epochs. Routing, parameter and total use
the sampled population. `r3_logprob/cross/` stores FP64 sums over the same
finite sampled tokens, with `r=a-b`, `s=b-c` and `h=c-d`. The three raw
products are `sum_rs`, `sum_rh` and `sum_sh`. Divide each by `n_tokens` and
multiply by two for its contribution to the mean squared total. The group
also stores `sum_r2`, `sum_s2`, `sum_h2`, `sum_total2` and `invalid_tokens`.
For stale trajectories h includes weight drift between the anchor and rollout.

Here `f_0` means the frozen PPO old-policy anchor, **not** the KL reference model.
In asynchronous training, the old-policy anchor can be newer than the rollout.
The diagnostic groups the `old - rollout` values by the weight versions used
to generate each trajectory.

The configured trainer loggers record the following metrics.

| Prefix | Signed log-ratio term |
| --- | --- |
| `r3_logprob/routing` | `training - replay` on the same current weights (zero for full R3) |
| `r3_logprob/routing_old` | Actual training minus strict replay log probability on the same old weights (sampled sessions) |
| `r3_logprob/policy_update_log_ratio` | Actual new minus actual old log probability (sampled sessions) |
| `r3_logprob/native_minus_replay` | Independent native probe minus strict replay on sampled R3 sessions |
| `r3_logprob/parameter` | `replay - old`: parameter update with rollout paths fixed |
| `r3_logprob/system` | `old - rollout` on trajectories generated entirely at the old-policy version (pure TIM) |
| `r3_logprob/async_stale_system_diff` | `old - rollout` on stale or cross-version trajectories (staleness + TIM), in async mode |
| `r3_logprob/total` | `training - rollout` on sampled sessions |
| `r3_logprob/replay_residual` | `replay - rollout`: remaining difference with rollout routes replayed |

Each prefix has `/token/` and `/sequence/` statistics: `count`, `mean`, `min`,
`max`, `std` (population), `l1`, `l2`, `absmean`, `rms`, and `absmax`.
For example: `r3_logprob/routing/token/absmax`.

In V1 async, the anchor version is `global_steps - 1`. In the fully async
DataProto trainer it is `current_param_version` at old-logprob recomputation.
A trajectory enters `system` when both generation version bounds equal the
anchor. It enters `async_stale_system_diff` when the oldest version predates
the anchor and the newest version is at or before it. A trajectory that spans
a sync boundary contributes its entire valid response to the latter group.
Missing or invalid bounds exclude the trajectory from both groups.
Every measured local update contributes. Each group's token and sequence
statistics are pooled across the cycle using its own observations. An empty
group reports zero counts. Earlier async runs included both groups in `system`.

- Token statistics include only `response_mask` tokens, weighted equally.
- Sequence values **sum signed token terms** per response before computing
  statistics. This corresponds to the sequence log-ratio in the decomposition;
  each nonempty response gets equal weight. Empty responses and V1's synthetic
  DP padding sequences are excluded.
- `l1 = sum(abs(value))`, `l2 = sqrt(sum(value**2))`; these depend on count.
  `absmean` and `rms` are the normalized counterparts for comparing batch sizes.
- `r3_logprob/closure_absmax` checks the maximum absolute token residual of
  `routing + parameter + (old - rollout) - total` over the valid tokens with all four observations (up to floating-point rounding).
- With no valid responses only counts are emitted. Invalid values at masked
  positions are ignored; nonfinite values at valid positions remain visible.

These are observed-token log-probability differences, not router gate probability
ratios or KL estimates. All passes use the engine's existing replay masks and
sentinel handling, including native routing where rollout routes are unavailable.
The recorded rollout probabilities must represent the intended q distribution
for the total to have that interpretation.

In full R3, total and replay residual are identical per token. Their published RMS can
differ because V1 samples sessions for total and uses all valid response tokens for the residual.
The independent native probe measures the effect of removing replay at the same weights.

For historical V1 full-R3 runs, compare the old routing series with `native_minus_replay`.
The old total and its routing-dependent cross terms used the hypothetical native score.
Historical DataProto diagnostics also used post-update weights. Keep those series separate.

When V1 runs with `parameter_sync_step > 1`, each global step also logs per-local-update snapshots under `r3_logprob/local_step/{k}/` (`k = 0, ..., parameter_sync_step - 1`) with zero extra forwards, containing `cross/*`, `token/rms` for core terms (`routing`, `routing_old`, `native_minus_replay`, `parameter`, `policy_update_log_ratio`, `total`, `replay_residual`, `system`, `async_stale_system_diff`), and `token/count` for `system` and `async_stale_system_diff`. `local_step/0` is the pre-first-update same-weight baseline ($\theta = \theta_0$).
