# SPDX-License-Identifier: Apache-2.0
"""Local stability of periodic behavior-policy delays in two-sample Gaussian GRPO.

See docs/reports/2026-12-14-grpo-delay-order.md for assumptions and derivation.
"""

import argparse
import math
from itertools import combinations

import numpy as np


def period_radius(delays, gain):
    """Spectral radius per period, with newest state in the first row."""
    product = np.eye(max(delays) + 1)
    for delay in delays:
        product = np.vstack((product[0] - gain * product[delay], product[:-1]))
    return float(np.max(np.abs(np.linalg.eigvals(product))))


def trajectory(delays, gain, periods=12):
    """Exact population dynamics. Track the norm of the full delay state."""
    state = np.full(max(delays) + 1, 0.01)
    norms = [np.linalg.norm(state)]
    for _ in range(periods):
        for delay in delays:
            x = state[0] - gain * math.sqrt(math.pi) / 2 * math.erf(state[delay])
            state = np.r_[x, state[:-1]]
        norms.append(np.linalg.norm(state))
    return np.array(norms)


def check_gradient():
    """Compare the analytic gradient with a sampled two-action GRPO estimator."""
    rng = np.random.default_rng(42)
    noise = rng.standard_normal((2, 250_000))
    for mean in (-0.5, 0.0, 0.5):
        a, b = mean + noise
        grad = np.sign(b**2 - a**2) * (a - b) / (2 * math.sqrt(2))
        exact = -math.erf(mean) / math.sqrt(2 * math.pi)
        np.testing.assert_allclose(grad.mean(), exact, atol=5 * grad.std() / math.sqrt(grad.size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", help="Optional path for a two-panel figure")
    args = parser.parse_args()
    check_gradient()
    gain = 0.7
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for j, lag in enumerate((3, 4)):
        schedules = {"Alternating": (1, lag) * 3, "Blocked": (1,) * 3 + (lag,) * 3}
        radii = []
        for positions in combinations(range(6), 3):
            seq = tuple(lag if i in positions else 1 for i in range(6))
            radii.append(period_radius(seq, gain))
        print(f"Lags 1 and {lag}: {sum(r > 1 for r in radii)}/{len(radii)} unstable (including rotations)")
        for (name, seq), color in zip(schedules.items(), ("#05756c", "#cf4533"), strict=True):
            radius = period_radius(seq, gain)
            path = trajectory(seq, gain, 30)
            print(name, seq, "period radius", radius, "final state norm", path[-1])
            if args.plot:
                ax = axes[j]
                gains = np.linspace(0.4, 0.85, 451)
                ax.plot(
                    gains,
                    [period_radius(seq, g) for g in gains],
                    color=color,
                    lw=2.4,
                    label=f"{name}   {''.join(map(str, seq))}",
                )
                ax.scatter(gain, radius, color=color, zorder=3)
                ax.annotate(
                    f"{radius:.3f}",
                    (gain, radius),
                    (7, 16 if radius > 1 else -15),
                    textcoords="offset points",
                    color=color,
                    weight="bold",
                )
        if args.plot:
            ax.axhline(1, color="#596978", linestyle="--", linewidth=1)
            ax.axvline(gain, color="#8999aa", linestyle=":", linewidth=1)
            ax.set(title=f"Delays of 1 and {lag} updates", xlabel="Effective gain", ylim=(0, 2.8))
            ax.legend(frameon=False, loc="upper left")
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
    if args.plot:
        axes[0].set_ylabel("Spectral radius per six updates")
        fig.suptitle("Gaussian GRPO    /    Local stability below the dashed line", weight="bold")
        fig.savefig(args.plot, dpi=150)


if __name__ == "__main__":
    main()
