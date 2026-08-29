"""
sweep_runner.py
==================
Tiny shared helper: builds the CLI command for one config and runs the
(now argparse-driven) rocket2d_env_w_stagedtraining_parametrized.py as
a subprocess, one fresh Python process per run, so every run gets a
clean interpreter state (no cross-run RNG contamination between configs
in the same sweep). Skips configs whose config.json already exists, so
sweeps are resumable / can be split across sessions.

Must live in the same directory as
rocket2d_env_w_stagedtraining_parametrized.py.
"""

import os
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN_SCRIPT = os.path.join(HERE, "rocket2d_env_w_stagedtraining_parametrized.py")
RUNS_DIR = os.path.join(HERE, "runs")

MAIN_BLOCK_STAGE_TIMESTEPS = (250_000, 150_000, 150_000, 200_000)


def run_dir_for(sweep_name, config_id, seed):
    safe_id = config_id.replace("/", "-")
    return os.path.join(RUNS_DIR, sweep_name, f"{safe_id}__seed{seed}")


def already_done(run_dir):
    return os.path.exists(os.path.join(run_dir, "config.json"))


def run_config(sweep_name, config_id, seed, extra_args, force=False):
    """extra_args: list of CLI flag strings, e.g.
    ['--gamma', '0.9', '--w-distance', '0.6']. --stage-timesteps,
    --seed, --save-dir, --record-history, --skip-plots are added here."""
    save_dir = run_dir_for(sweep_name, config_id, seed)
    if already_done(save_dir) and not force:
        print(f"[skip] {sweep_name}/{config_id} seed={seed} already complete "
              f"-> {save_dir}")
        return save_dir

    os.makedirs(save_dir, exist_ok=True)
    cmd = [sys.executable, MAIN_SCRIPT] + extra_args + [
        "--seed", str(seed),
        "--save-dir", save_dir,
        "--record-history",
        "--skip-plots",
        "--verbose", "0",
    ]
    print(f"[run] {sweep_name}/{config_id} seed={seed}\n      {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=HERE)
    if result.returncode != 0:
        raise RuntimeError(f"Run failed: {sweep_name}/{config_id} seed={seed} "
                            f"(exit code {result.returncode})")
    return save_dir


def stage_timesteps_arg(stage_timesteps):
    return ["--stage-timesteps", ",".join(str(int(t)) for t in stage_timesteps)]
