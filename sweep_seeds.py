"""
sweep_seeds.py
================

Independent / resumable: `python sweep_seeds.py`. Already-completed seeds
are skipped, so you can add more seeds later without redoing work.
"""

from sweep_runner import run_config, stage_timesteps_arg, MAIN_BLOCK_STAGE_TIMESTEPS

SWEEP_NAME = "seeds"
CONFIG_ID = "baseline"

# 5 seeds is enough to get a rough std without being too slow; add more
# later by just re-running this script -- completed seeds are skipped.
SEEDS = [0, 1, 2, 3, 4]

if __name__ == "__main__":
    extra_args = stage_timesteps_arg(MAIN_BLOCK_STAGE_TIMESTEPS) + ["--curriculum", "default"]
    for seed in SEEDS:
        run_config(SWEEP_NAME, CONFIG_ID, seed, extra_args)
    print("\nSeed sweep complete. Run `python plot_seeds_sweep.py`")
