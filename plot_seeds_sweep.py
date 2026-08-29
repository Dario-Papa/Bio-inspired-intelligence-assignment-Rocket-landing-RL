"""
plot_seeds_sweep.py
======================
Reads runs/seeds/* (produced by sweep_seeds.py) and produces:

  1. seeds_learning_curves.png
     Rolling soft-landing rate vs. timesteps, one line per seed, under
     otherwise identical ("normal conditions") settings. shows how much
     spread comes from the seed alone.

  2. seeds_final_performance.png
     Final soft-landing rate & mean quality per seed (bar chart) plus the
     computed mean +/- std.
"""

import numpy as np
import matplotlib.pyplot as plt

from plotting_utils import (load_sweep_history, final_performance,
                             rolling_soft_landing_rate, savefig)

SWEEP_NAME = "seeds"
CONFIG_ID = "baseline"


def main():
    history = load_sweep_history(SWEEP_NAME)
    if history.empty:
        print(f"No completed runs found under runs/{SWEEP_NAME}/ yet.")
        return

    seeds = sorted(history["seed"].unique())

    # --- Plot 1: learning curves per seed ---
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.get_cmap("tab10")
    for i, seed in enumerate(seeds):
        g = rolling_soft_landing_rate(history, CONFIG_ID, seed=seed, window=50)
        ax.plot(g["timestep"], g["rolling_soft_rate"], color=cmap(i),
                alpha=0.8, label=f"seed {seed}")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Rolling soft-landing rate (window=50)")
    ax.set_title("Baseline learning curves across seeds (normal conditions)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "seeds_learning_curves.png")

    # --- Plot 2: final performance per seed + mean/std ---
    perf = final_performance(history, window=50)
    perf = perf[perf["config_id"] == CONFIG_ID].sort_values("seed")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(len(perf))
    for ax, col, title in zip(axes, ["soft_landing_rate", "mean_quality"],
                                ["Soft-landing rate", "Mean landing quality"]):
        vals = perf[col].values
        ax.bar(x, vals, color="tab:blue", alpha=0.7)
        mean, std = np.nanmean(vals), np.nanstd(vals)
        ax.axhline(mean, color="black", linestyle="--", linewidth=1.5,
                    label=f"mean={mean:.3f}, std={std:.3f}")
        ax.fill_between([-0.5, len(perf) - 0.5], mean - std, mean + std,
                         color="gray", alpha=0.2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"seed {s}" for s in perf["seed"]])
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    savefig(fig, "seeds_final_performance.png")

    print("\nBaseline (normal-conditions) performance by seed:")
    print(perf[["seed", "soft_landing_rate", "mean_quality"]].to_string(index=False))
    print(f"\nsoft_landing_rate: mean={perf['soft_landing_rate'].mean():.3f} "
          f"std={perf['soft_landing_rate'].std():.3f}")
    print(f"mean_quality:      mean={perf['mean_quality'].mean():.3f} "
          f"std={perf['mean_quality'].std():.3f}")
    print("\n>>> Use these std values as the reference noise floor when "
          "interpreting the single-seed weights/curriculum/gamma/timesteps "
          "sweeps. Differences smaller than this shouldn't be over-read.")


if __name__ == "__main__":
    main()
