# How to run

## Main code

```
python rocket2d\_env\_w\_stagedtraining\_parametrized.py
```

Trains the PPO agent on the full 4-stage curriculum (250k/150k/150k/200k
timesteps) with default settings, then shows the learning curve, example
trajectories, and a landing animation. All parameters (weights, curriculum,
gamma, seed, etc.) can also be passed as command-line flags — run with
`--help` for the full list.

## Sweep scripts

Each trains several configurations of the agent and saves the results
(model, normalization stats, episode history) under `runs/`.

* `sweep\_seeds.py`: trains the default configuration with 5 different
seeds, to measure how much performance varies from randomness alone.
* `sweep\_weights.py`: trains with different values of the reward-shaping
weights, one at a time.
* `sweep\_curriculum.py`: trains with different curriculum structures
(default, no curriculum, front-loaded, back-loaded).
* `sweep\_timesteps.py`: trains with different total training budgets
(25%, 50%, 75%, 100% of the default).

## Plot scripts

Each reads the results of its matching sweep and saves figures under
`figures/`. Run after the corresponding sweep has finished.

* `plot\_seeds\_sweep.py`
* `plot\_weights\_sweep.py`
* `plot\_curriculum\_sweep.py`
* `plot\_timesteps\_sweep.py`

## Solution analysis

```
python analyze\_policy.py
```

Loads the trained agent from `sweep\_seeds.py`'s seed-0 run and produces
the policy/solution analysis figures: action heatmaps, learned value
function vs. the hand-designed potential, robustness map, landing
precision, and example trajectories.

## Helper files (not run directly)

`sweep\_runner.py` and `plotting\_utils.py` contain shared code used by the
scripts above.

