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

"""Advantage and policy drift on the actual training path, before any optimizer update."""

from collections import defaultdict

import numpy as np


def collect_sessions(batch, keys, tags, version):
    """Combine all outputs of a V1 session before averaging over its valid tokens."""
    grouped = defaultdict(list)
    for i, (key, tag) in enumerate(zip(keys, tags, strict=True)):
        if not tag.get("is_padding", False):
            uid, session, _ = key.rsplit("_", 2)
            grouped[uid, session].append(i)

    rows = []
    for (uid, _), indices in grouped.items():
        n = 0
        h_sum = ratio_sum = 0.0
        advantage = None
        versions = []
        for i in indices:
            indices_i = batch["response_mask"][i].nonzero().flatten()
            if not indices_i.numel():
                continue
            # The GRPO advantage is constant over all valid tokens of a session.
            advantage = batch["advantages"][i, indices_i[0]].item()
            old = batch["old_log_probs"][i].index_select(0, indices_i).double()
            rollout = batch["rollout_log_probs"][i].index_select(0, indices_i).double()
            n += old.numel()
            h = old - rollout
            h_sum += h.sum().item()
            # TransferQueue fields are on the host. Avoid a threaded torch kernel per short row.
            with np.errstate(over="ignore", invalid="ignore"):
                ratio_sum += np.expm1(h.detach().cpu().numpy()).sum()
            versions.append(tags[i].get("max_global_steps"))
        if n and np.isfinite([h_sum, advantage]).all():
            lag = version - max(versions) if all(v is not None and 0 <= v <= version for v in versions) else None
            rows.append(dict(uid=uid, n=n, a=advantage, h=h_sum / n, ratio_delta=ratio_sum / n, lag=lag))
    return rows


def summarize_sessions(rows, group_size):
    """Pool the entire publication cycle. Never average local quantiles or bucket means."""
    if not rows:
        return {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["uid"]].append(row)
    a, h, n = (np.asarray([r[k] for r in rows]) for k in ("a", "h", "n"))
    result = {"token/mean_ah": np.average(a * h, weights=n), "sessions": len(rows)}
    result["token/common_h"] = (
        sum(np.mean([r["h"] for r in group]) * sum(r["n"] * r["a"] for r in group) for group in groups.values())
        / n.sum()
    )
    result["token/centered_ah"] = result["token/mean_ah"] - result["token/common_h"]
    for sign, keep in (("positive", a > 0), ("negative", a < 0)):
        result[f"{sign}/sessions"] = keep.sum()
        if keep.any():
            result[f"{sign}/mean_h"] = h[keep].mean()
            result[f"{sign}/mean_length"] = n[keep].mean()

    buckets = defaultdict(list)
    ratio_pg = []
    complete = 0
    for group in groups.values():
        if len(group) != group_size:
            continue
        complete += 1
        if not any(r["a"] for r in group):
            continue
        pg = np.mean([r["a"] * r["h"] for r in group])
        buckets["active"].append(pg)
        if all(np.isfinite(r["ratio_delta"]) for r in group):
            ratio_pg.append(np.mean([r["a"] * r["ratio_delta"] for r in group]))
        if all(r["lag"] is not None for r in group):
            lag = np.mean([r["lag"] for r in group])
            bucket = "lt2" if lag < 2 else "2_to_lt5" if lag < 5 else "ge5"
            buckets[f"lag/{bucket}"].append(pg)

    result["complete_groups"] = complete
    result["active/finite_ratio_groups"] = len(ratio_pg)
    if ratio_pg:
        result["active/mean_ratio_pg"] = np.mean(ratio_pg)
    result["active/groups"] = len(buckets["active"])
    for name, values in buckets.items():
        if not values:
            continue
        pg = np.asarray(values)
        result[f"{name}/groups"] = len(pg)
        result[f"{name}/mean_pg"] = pg.mean()
        result[f"{name}/positive_fraction"] = (pg > 0).mean()
        result[f"{name}/negative_fraction"] = (pg < 0).mean()
        for q in (10, 50, 90):
            result[f"{name}/p{q}"] = np.percentile(pg, q)
    return {f"adv_staleness/{key}": float(value) for key, value in result.items()}
