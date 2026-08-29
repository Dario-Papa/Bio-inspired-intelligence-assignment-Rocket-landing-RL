"""
plot_weights_sweep.py
========================
Reads runs/weights/* (produced by sweep_weights.py; single seed per
config) and produces:

  1. weights_sensitivity.png
     One panel per swept weight: final soft-landing rate & mean quality vs.
     that weight's value.

  2. weights_learning_curves.png
     Rolling soft-landing rate vs. timesteps, default vs. the most extreme
     value of each swept weight.

  3. weights_trajectories.png
     Overlaid example landing trajectories, default vs. the most extreme
     value of the most sensitive weight.
"""

import numpy as np
import matplotlib.pyplot as plt

from plotting_utils import (load_sweep_history, load_sweep_configs,
                             final_performance, rolling_soft_landing_rate,
                             load_run, savefig)
from sweep_weights import SWEEP_VALUES, DEFAULTS
import rocket2d_env_w_stagedtraining_parametrized as base

SWEEP_NAME = "weights"
SEED_SWEEP_NAME = "seeds"  # for the reference noise-floor band


def parse_param_value(config_id):
    if config_id == "default":
        return None, None
    param, value = config_id.split("=")
    return param, float(value)


def baseline_std():
    """Pull soft_landing_rate / mean_quality std from the seed sweep, if
    it's been run -- used as a reference band. Returns (None, None) if not
    available yet."""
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
    perf[["param", "value"]] = perf["config_id"].apply(
        lambda c: pd_series(parse_param_value(c)))

    default_row = perf[perf["config_id"] == "default"]
    soft_std, quality_std = baseline_std()

    params = list(SWEEP_VALUES.keys())
    fig, axes = plt.subplots(1, len(params), figsize=(4 * len(params), 4))
    if len(params) == 1:
        axes = [axes]
    for ax, param in zip(axes, params):
        sub = perf[perf["param"] == param].sort_values("value")
        # include the default point on every panel for reference
        if not default_row.empty:
            default_val = DEFAULTS[param]
            sub = pd_concat_default(sub, default_row, default_val)
        ax.plot(sub["value"], sub["soft_landing_rate"], marker="o")
        if not default_row.empty:
            d = default_row["soft_landing_rate"].iloc[0]
            ax.axhline(d, color="gray", linestyle="--", linewidth=1, label="default")
            # if soft_std:
            #     ax.fill_between(sub["value"], d - soft_std, d + soft_std,
            #                      color="gray", alpha=0.15,
            #                      label="baseline seed std")
        ax.axvline(DEFAULTS[param], color="black", linestyle=":", linewidth=1)
        ax.set_xlabel(param)
        ax.set_ylabel("Soft-landing rate")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(param)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    savefig(fig, "weights_sensitivity.png")

    # --- learning curves: default vs. extremes ---
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = {"default"}
    _plot_learning_curve(ax, history, "default", "black")
    cmap = plt.get_cmap("tab10")
    for i, param in enumerate(params):
        sub = perf[perf["param"] == param]
        if sub.empty:
            continue
        for extreme_id in [sub.loc[sub["value"].idxmin(), "config_id"],
                             sub.loc[sub["value"].idxmax(), "config_id"]]:
            if extreme_id not in plotted:
                _plot_learning_curve(ax, history, extreme_id, cmap(i))
                plotted.add(extreme_id)
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Rolling soft-landing rate (window=50)")
    ax.set_title("Learning curves: default vs. extreme shaping weights")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    savefig(fig, "weights_learning_curves.png")

    # --- example trajectories: default vs. most sensitive param's extremes ---
    swept = perf[perf["param"].notna()]
    if not swept.empty:
        spread = swept.groupby("param")["soft_landing_rate"].apply(lambda s: s.max() - s.min())
        most_sensitive = spread.idxmax()
        sub = perf[perf["param"] == most_sensitive]
        lo_id = sub.loc[sub["value"].idxmin(), "config_id"]
        hi_id = sub.loc[sub["value"].idxmax(), "config_id"]

        fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)
        for ax, config_id in zip(axes, ["default", lo_id, hi_id]):
            matches = configs[configs["config_id"] == config_id]["run_dir"]
            if matches.empty:
                continue
            model, venv, stage = load_run(matches.iloc[0])
            for _ in range(5):
                states, actions, env = base.rollout_episode(model, venv, stage=stage)
                ax.plot(states[:, 0], states[:, 1], alpha=0.7)
            ax.scatter([0], [0], color="green", marker="x", s=80)
            ax.set_title(config_id, fontsize=9)
            ax.set_xlabel("x (m)")
        axes[0].set_ylabel("y (m, altitude)")
        fig.suptitle(f"Example trajectories: default vs. extreme '{most_sensitive}' "
                      "(5 rollouts each, hardest stage)")
        ax.set_xlim(-200 * 0.5, 200 * 0.5)
        ax.set_ylim(0, 400)
        savefig(fig, "weights_trajectories.png")

    print("\nSummary table:")
    print(perf[["config_id", "param", "value", "soft_landing_rate", "mean_quality"]]
          .to_string(index=False))


def pd_series(tup):
    import pandas as pd
    return pd.Series(tup, index=["param", "value"])


def pd_concat_default(sub, default_row, default_val):
    import pandas as pd
    row = default_row.copy()
    row["value"] = default_val
    return pd.concat([sub, row], ignore_index=True).sort_values("value")


def _plot_learning_curve(ax, history, config_id, color):
    seeds = sorted(history[history["config_id"] == config_id]["seed"].unique())
    for j, seed in enumerate(seeds):
        g = rolling_soft_landing_rate(history, config_id, seed=seed, window=50)
        ax.plot(g["timestep"], g["rolling_soft_rate"], color=color, alpha=0.8,
                label=config_id if j == 0 else None)


if __name__ == "__main__":
    main()
