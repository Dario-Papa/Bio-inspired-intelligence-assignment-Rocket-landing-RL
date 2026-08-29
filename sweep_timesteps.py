"""
sweep_timesteps.py
====================
Scales the total curriculum budget by a few factors, single seed per
config, to see roughly where performance plateaus.

Independent / resumable: `python sweep_timesteps.py`.
"""

from sweep_runner import run_config, stage_timesteps_arg, MAIN_BLOCK_STAGE_TIMESTEPS

SWEEP_NAME = "timesteps"
SEED = 0

SCALE_FACTORS = {
    "25pct":  0.25,
    "50pct":  0.50,
    "75pct":  0.75,
    "100pct": 1.00,  # = the main-block budget used by every other sweep
    "125pct": 1.25,
    "150pct": 1.50
}


def scaled_timesteps(scale):
    return tuple(int(round(t * scale)) for t in MAIN_BLOCK_STAGE_TIMESTEPS)


if __name__ == "__main__":
    for config_id, scale in SCALE_FACTORS.items():
        extra_args = stage_timesteps_arg(scaled_timesteps(scale))
        run_config(SWEEP_NAME, config_id, SEED, extra_args)
    print("\nTimesteps sweep complete. Run `python plot_timesteps_sweep.py`.")
