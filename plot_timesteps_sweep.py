"""
plot_timesteps_sweep.py
=========================
Reads runs/timesteps/* (single seed per budget) and produces:

  1. timesteps_convergence.png
     Final soft-landing rate & mean quality vs. total budget.

  2. timesteps_learning_curves.png
     Rolling soft-landing rate vs. timesteps, overlaid for every budget.
"""

import numpy as np
import matplotlib.pyplot as plt

from plotting_utils import (load_sweep_history, load_sweep_configs,
                             final_performance, rolling_soft_landing_rate,
                             savefig)
from sweep_timesteps import SCALE_FACTORS

SWEEP_NAME = "timesteps"
SEED_SWEEP_NAME = "seeds"
BUDGET_ORDER = list(SCALE_FACTORS.keys())


def budget_sort_key(config_id):
    return BUDGET_ORDER.index(config_id) if config_id in BUDGET_ORDER else 999


def baseline_std():
    hist = load_sweep_history(SEED_SWEEP_NAME)
    if hist.empty:
        return None, None
    perf = final_performance(hist, window=50)
    return perf["soft_landing_rate"].std(), perf["mean_quality"].std()


def main():
    history = load_sweep_history(SWEEP_NAME)
    if history.empty:
        print(f"No completed runs found under runs/{SWEEP_NAME}/ yet.")
        return
    configs = load_sweep_configs(SWEEP_NAME)

    perf = final_performance(history, window=50)
    perf["order"] = perf["config_id"].map(budget_sort_key)
    perf = perf.sort_values("order")

    totals = (configs.groupby("config_id")["resolved_stage_timesteps"]
              .first().apply(lambda st: sum(st)))
    perf["total_timesteps"] = perf["config_id"].map(totals)
    soft_std, quality_std = baseline_std()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.plot(perf["total_timesteps"], perf["soft_landing_rate"], marker="o")
    # if soft_std is not None and "100pct" in perf["config_id"].values:
    #     d = perf[perf["config_id"] == "100pct"]["soft_landing_rate"].iloc[0]
    #     ax.fill_between(perf["total_timesteps"], d - soft_std, d + soft_std,
    #                      color="gray", alpha=0.15, label="baseline seed std")
    #     ax.legend(fontsize=8)
    ax.set_xlabel("Total training timesteps")
    ax.set_ylabel("Soft-landing rate (last 50 episodes)")
    ax.set_title("Final performance vs. training budget")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(perf["total_timesteps"], perf["mean_quality"], marker="o", color="tab:blue")
    ax.set_xlabel("Total training timesteps")
    ax.set_ylabel("Mean landing quality (last 50 episodes)")
    ax.set_title("Final landing quality vs. training budget")
    ax.grid(alpha=0.3)
    savefig(fig, "timesteps_convergence.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    config_ids = sorted(history["config_id"].unique(), key=budget_sort_key)
    cmap = plt.get_cmap("viridis")
    for i, config_id in enumerate(config_ids):
        color = cmap(i / max(len(config_ids) - 1, 1))
        g = rolling_soft_landing_rate(history, config_id, window=50)
        ax.plot(g["timestep"], g["rolling_soft_rate"], color=color, alpha=0.85,
                label=config_id)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Rolling soft-landing rate (window=50)")
    ax.set_title("Learning curves across training budgets")
    ax.legend(title="Budget")
    ax.grid(alpha=0.3)
    savefig(fig, "timesteps_learning_curves.png")

    print("\nSummary table:")
    print(perf[["config_id", "total_timesteps", "soft_landing_rate", "mean_quality"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
