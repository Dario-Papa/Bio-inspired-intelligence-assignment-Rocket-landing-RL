"""
sweep_curriculum.py
=====================
Compares curriculum-structure variants (staged/default, no-curriculum,
reversed, front-loaded, back-loaded budget) at equal total budget.


Independent / resumable: `python sweep_curriculum.py`.
"""

from sweep_runner import run_config, stage_timesteps_arg, MAIN_BLOCK_STAGE_TIMESTEPS

SWEEP_NAME = "curriculum"
SEED = 0
TIMESTEPS = MAIN_BLOCK_STAGE_TIMESTEPS

CURRICULA = ["default", "no_curriculum", "front_loaded", "back_loaded"]  # removed: "reversed"

if __name__ == "__main__":
    base_args = stage_timesteps_arg(TIMESTEPS)
    for curriculum in CURRICULA:
        run_config(SWEEP_NAME, curriculum, SEED,
                   base_args + ["--curriculum", curriculum])
    print("\nCurriculum sweep complete. Run `python plot_curriculum_sweep.py`.")
