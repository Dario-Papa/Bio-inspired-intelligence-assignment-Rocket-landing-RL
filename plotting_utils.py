"""
plotting_utils.py
==================
Shared helpers for turning saved sweep runs (runs/<sweep>/<config>__seed<N>/)
into the DataFrames used by every plot_*.py script. Reads the flat
config.json written directly by rocket2d_env_w_stagedtraining_diagnostics_only.py's
argparse __main__ block (one key per CLI flag), not a nested schema.
"""

import os
import json
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sweep_runner import RUNS_DIR, MAIN_SCRIPT
import rocket2d_env_w_stagedtraining_parametrized as base

OUTCOME_COLORS = {
    "soft_landing": "tab:green",
    "hard_landing": "tab:olive",
    "crash": "tab:red",
    "out_of_bounds": "tab:purple",
    "too_tilted": "tab:orange",
    "timeout": "tab:gray",
}


def list_runs(sweep_name):
    pattern = os.path.join(RUNS_DIR, sweep_name, "*__seed*")
    dirs = [d for d in sorted(glob.glob(pattern)) if os.path.isdir(d)]
    return [d for d in dirs if os.path.exists(os.path.join(d, "config.json"))]


def _parse_run_dir_name(run_dir):
    name = os.path.basename(run_dir)
    config_id, seed_part = name.rsplit("__seed", 1)
    return config_id, int(seed_part)


def load_sweep_history(sweep_name):
    """Concatenate every run's episode_history.csv, tagged with
    config_id/seed, for learning-curve style plots."""
    frames = []
    for run_dir in list_runs(sweep_name):
        config_id, seed = _parse_run_dir_name(run_dir)
        hist_path = os.path.join(run_dir, "episode_history.csv")
        if not os.path.exists(hist_path):
            continue
        df = pd.read_csv(hist_path)
        df["config_id"] = config_id
        df["seed"] = seed
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["timestep", "episode", "outcome", "quality",
                                       "episode_reward", "config_id", "seed"])
    return pd.concat(frames, ignore_index=True)


def load_sweep_configs(sweep_name):
    """One row per run: full flat config (gamma, ent_coef, w_distance, ...,
    resolved_stage_timesteps, train_time_sec) plus config_id/seed/run_dir."""
    rows = []
    for run_dir in list_runs(sweep_name):
        config_id, seed = _parse_run_dir_name(run_dir)
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        row = dict(config_id=config_id, seed=seed, run_dir=run_dir)
        row.update(cfg)
        rows.append(row)
    return pd.DataFrame(rows)


def final_performance(history_df, window=50):
    """For each (config_id, seed): soft-landing rate & mean quality over
    the LAST `window` completed episodes -- "how good is the policy by the
    end of training"."""
    rows = []
    for (config_id, seed), g in history_df.groupby(["config_id", "seed"]):
        g = g.sort_values("timestep")
        tail = g.tail(window)
        soft_rate = (tail["outcome"] == "soft_landing").mean()
        mean_quality = tail["quality"].mean()
        rows.append(dict(config_id=config_id, seed=seed,
                          soft_landing_rate=soft_rate,
                          mean_quality=mean_quality,
                          n_episodes=len(g)))
    return pd.DataFrame(rows)


def summarize_over_seeds(perf_df, group_col="config_id"):
    agg = perf_df.groupby(group_col).agg(
        soft_landing_rate_mean=("soft_landing_rate", "mean"),
        soft_landing_rate_std=("soft_landing_rate", "std"),
        mean_quality_mean=("mean_quality", "mean"),
        mean_quality_std=("mean_quality", "std"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    return agg


def rolling_soft_landing_rate(history_df, config_id, seed=None, window=50):
    g = history_df[history_df["config_id"] == config_id]
    if seed is not None:
        g = g[g["seed"] == seed]
    g = g.sort_values("timestep").copy()
    g["is_soft"] = (g["outcome"] == "soft_landing").astype(float)
    g["rolling_soft_rate"] = g["is_soft"].rolling(window, min_periods=1).mean()
    return g


def load_run(run_dir, stage=None):
    """Reload a saved (model, venv) pair for policy analysis / rollouts.
    stage defaults to the hardest DEFAULT_STAGES stage if not given."""
    if stage is None:
        stage = len(base.Rocket2D.DEFAULT_STAGES) - 1
    return base.load_trained(run_dir, stage=stage) + (stage,)


def savefig(fig, name, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return path
