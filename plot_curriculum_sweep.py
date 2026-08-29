"""
plot_curriculum_sweep.py
===========================
Reads runs/curriculum/*  and produces:

  1. curriculum_learning_curves.png
     Rolling soft-landing rate vs. timesteps, overlaid for every variant.

  2. curriculum_final_performance.png
     Final soft-landing rate & mean quality per variant (bar chart).

  3. curriculum_sample_efficiency.png
     Timesteps needed to first reach a fixed soft-landing-rate threshold,
     per variant.
"""

import numpy as np
import matplotlib.pyplot as plt

from plotting_utils import (load_sweep_history, final_performance,
                             rolling_soft_landing_rate, savefig)
from sweep_curriculum import CURRICULA

SWEEP_NAME = "curriculum"
SEED_SWEEP_NAME = "seeds"
THRESHOLD = 0.5


def baseline_std():
    hist = load_sweep_history(SEED_SWEEP_NAME)
    if hist.empty:
        return None, None
    perf = final_performance(hist, window=50)
    return perf["soft_landing_rate"].std(), perf["mean_quality"].std()


def order_key(config_id):
    return CURRICULA.index(config_id) if config_id in CURRICULA else 999


def timesteps_to_threshold(history, config_id, seed, threshold, window=50):
    g = rolling_soft_landing_rate(history, config_id, seed=seed, window=window)
    hit = g[g["rolling_soft_rate"] >= threshold]
    return hit["timestep"].iloc[0] if not hit.empty else np.nan


def main():
    history = load_sweep_history(SWEEP_NAME)
    if history.empty:
        print(f"No completed runs found under runs/{SWEEP_NAME}/ yet.")
        return

    perf = final_performance(history, window=50)
    perf["order"] = perf["config_id"].map(order_key)
    perf = perf.sort_values("order")
    soft_std, quality_std = baseline_std()

    # --- Plot 1: learning curves overlaid ---
    fig, ax = plt.subplots(figsize=(8, 5))
    config_ids = sorted(history["config_id"].unique(), key=order_key)
    cmap = plt.get_cmap("tab10")
    for i, config_id in enumerate(config_ids):
        seeds = sorted(history[history["config_id"] == config_id]["seed"].unique())
        for j, seed in enumerate(seeds):
            g = rolling_soft_landing_rate(history, config_id, seed=seed, window=50)
            ax.plot(g["timestep"], g["rolling_soft_rate"], color=cmap(i), alpha=0.8,
                    label=config_id if j == 0 else None)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Rolling soft-landing rate (window=50)")
    ax.set_title("Learning curves across curriculum variants")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    savefig(fig, "curriculum_learning_curves.png")

    # --- Plot 2: final performance bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(perf))
    colors = [cmap(order_key(c)) for c in perf["config_id"]]

    ax = axes[0]
    ax.bar(x, perf["soft_landing_rate"], color=colors)
    # if soft_std is not None:
    #     default_val = perf[perf["config_id"] == "default"]["soft_landing_rate"]
    #     if not default_val.empty:
    #         d = default_val.iloc[0]
    #         ax.axhspan(d - soft_std, d + soft_std, color="gray", alpha=0.15,
    #                     label="baseline seed std (around 'default')")
    #         ax.legend(fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(perf["config_id"], rotation=30, ha="right")
    ax.set_ylabel("Soft-landing rate (last 50 episodes)")
    ax.set_title("Final performance by curriculum variant")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    ax.bar(x, perf["mean_quality"], color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(perf["config_id"], rotation=30, ha="right")
    ax.set_ylabel("Mean landing quality (last 50 episodes)")
    ax.set_title("Final landing quality by curriculum variant")
    ax.grid(alpha=0.3, axis="y")
    savefig(fig, "curriculum_final_performance.png")

    # --- Plot 3: sample efficiency ---
    rows = []
    for config_id in config_ids:
        seeds = sorted(history[history["config_id"] == config_id]["seed"].unique())
        for seed in seeds:
            t = timesteps_to_threshold(history, config_id, seed, THRESHOLD)
            rows.append(dict(config_id=config_id, timesteps_to_threshold=t))
    import pandas as pd
    eff = pd.DataFrame(rows)
    eff["order"] = eff["config_id"].map(order_key)
    eff = eff.sort_values("order")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(eff))
    reached = eff["timesteps_to_threshold"].notna()
    ax.bar(x, eff["timesteps_to_threshold"].fillna(0),
           color=[cmap(order_key(c)) for c in eff["config_id"]])
    for xi, r in zip(x, reached):
        if not r:
            ax.annotate("never reached", (xi, 0), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(eff["config_id"], rotation=30, ha="right")
    ax.set_ylabel(f"Timesteps to reach {int(THRESHOLD*100)}% soft-landing rate")
    ax.set_title("Sample efficiency by curriculum variant")
    ax.grid(alpha=0.3, axis="y")
    savefig(fig, "curriculum_sample_efficiency.png")

    print("\nFinal performance summary:")
    print(perf[["config_id", "soft_landing_rate", "mean_quality"]].to_string(index=False))
    print("\nSample efficiency:")
    print(eff[["config_id", "timesteps_to_threshold"]].to_string(index=False))


if __name__ == "__main__":
    main()
