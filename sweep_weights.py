"""
sweep_weights.py
==================
Sweeps the four potential-shaping weights one at a time around their
defaults. Single seed per config (time budget).

Independent / resumable: `python sweep_weights.py`.
"""

from sweep_runner import run_config, stage_timesteps_arg, MAIN_BLOCK_STAGE_TIMESTEPS

SWEEP_NAME = "weights"
SEED = 0
TIMESTEPS = MAIN_BLOCK_STAGE_TIMESTEPS

DEFAULTS = dict(w_distance=0.3, w_velocity_base=0.2, w_velocity_alt=0.8,
                w_angle_base=0.2, w_angle_alt=1.2, w_omega=0.05)  # changed w_angle_base=1.0 from ...=0.2

SWEEP_VALUES = {
    # weight on lateral+altitude distance-to-pad in Phi(s); default 0.3
    "w_distance":     [0.1, 0.5, 1.5, 4.0],
    # altitude-dependent part of the velocity weight; default 0.8
    "w_velocity_alt": [0.2, 0.8, 2.0],
    # altitude-dependent part of the tilt-angle weight; default 1.2
    "w_angle_alt":    [0.4, 1.2, 2.4],
    # weight on angular velocity damping; default 0.05
    "w_omega":        [0.0, 0.05, 0.2],
}

FLAG_NAME = {  # maps python-side param name -> CLI flag
    "w_distance": "--w-distance",
    "w_velocity_base": "--w-velocity-base",
    "w_velocity_alt": "--w-velocity-alt",
    "w_angle_base": "--w-angle-base",
    "w_angle_alt": "--w-angle-alt",
    "w_omega": "--w-omega",
}


def build_configs():
    configs = {"default": []}
    for param, values in SWEEP_VALUES.items():
        for v in values:
            if v == DEFAULTS[param]:
                continue  # already covered by "default"
            config_id = f"{param}={v}"
            configs[config_id] = [FLAG_NAME[param], str(v)]
    return configs


if __name__ == "__main__":
    base_args = stage_timesteps_arg(TIMESTEPS)
    for config_id, weight_args in build_configs().items():
        run_config(SWEEP_NAME, config_id, SEED, base_args + weight_args)
    print("\nWeights sweep complete. Run `python plot_weights_sweep.py`.")
