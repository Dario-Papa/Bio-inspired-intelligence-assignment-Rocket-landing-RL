"""
analyze_policy.py
====================
Solution/policy analysis for the FINAL trained policy (seed 0, from
runs/seeds/baseline__seed0/, produced by sweep_seeds.py). Loads that saved
model+VecNormalize once and produces every plot below from it, no
retraining needed.

Produces, under figures/solution_analysis/:

  1. action_slices.png
     Throttle vs. (altitude, vertical speed) -- the "braking profile".
     Gimbal vs. (x, vx) -- lateral-correction strategy.
     Gimbal vs. (theta, omega) -- attitude-damping strategy.
     Throttle vs. (x, y) -- spatial throttle map.

  2. value_vs_potential.png
     The learned critic V(s) vs. the hand-designed potential Phi(s), same
     (altitude, vertical speed) slice, plus a scatter + correlation over
     states pulled from real rollouts.

  3. robustness_map.png
     Grid over initial (x, vy) at the hardest stage, one deterministic
     rollout per cell, colored by outcome and by landing quality.

  4. terminal_state_distributions.png
     Histograms of landing x / speed / angle across many natural rollouts.

  5. action_timeseries.png
     Throttle & gimbal vs. time for one representative descent.

  6. trajectories_by_stage.png
     Example trajectories at each of the 4 curriculum stages, overlaid.

Run: `python analyze_policy.py`
"""

import os

import numpy as np
import torch as th
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

import rocket2d_env_w_stagedtraining_parametrized as base

Rocket2D = base.Rocket2D

RUN_DIR = os.path.join("runs", "seeds", "baseline__seed0")
OUTDIR = os.path.join("figures", "solution_analysis")
HARDEST_STAGE = len(Rocket2D.DEFAULT_STAGES) - 1
STATE_DIMS = ["x", "y", "vx", "vy", "theta", "omega"]

OUTCOME_COLORS = {
    "soft_landing": "tab:green",
    "hard_landing": "tab:olive",
    "crash": "tab:red",
    "out_of_bounds": "tab:purple",
    "too_tilted": "tab:orange",
    "timeout": "tab:gray",
}


def load_final_policy():
    model, venv = base.load_trained(RUN_DIR, stage=HARDEST_STAGE)
    env = venv.envs[0]  # raw Rocket2D, for physical constants (min_throttle etc.)
    return model, venv, env


def savefig(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ----------------------------------------------------------------------
# Grid-query helpers: build a 2D grid of synthetic states, holding four
# dimensions fixed, then query the policy / critic / potential at every
# grid point in one batch.
# ----------------------------------------------------------------------

def make_grid_states(fixed, dim1, grid1, dim2, grid2):
    """fixed: dict with all six state variable defaults.
    Returns states array of shape (len(grid1), len(grid2), 6), plus the
    two meshgrids (dim1 varies along axis 0, dim2 along axis 1)."""
    G1, G2 = np.meshgrid(grid1, grid2, indexing="ij")
    states = np.zeros(G1.shape + (6,), dtype=np.float64)
    for i, name in enumerate(STATE_DIMS):
        states[..., i] = fixed[name]
    states[..., STATE_DIMS.index(dim1)] = G1
    states[..., STATE_DIMS.index(dim2)] = G2
    return states, G1, G2


def query_actions(model, venv, states):
    """Normalize states through the trained VecNormalize stats (the policy
    was trained on normalized observations -- querying it on raw states
    directly gives meaningless output), then batch-predict."""
    flat = states.reshape(-1, 6).astype(np.float32)
    norm = venv.normalize_obs(flat)
    actions, _ = model.predict(norm, deterministic=True)
    return actions.reshape(states.shape[:-1] + (2,))


def actions_to_physical(actions, env):
    throttle_cmd, gimbal_cmd = actions[..., 0], actions[..., 1]
    throttle = env.min_throttle + (throttle_cmd + 1.0) / 2.0 * (1.0 - env.min_throttle)
    gimbal_deg = np.degrees(gimbal_cmd * env.max_gimbal)
    return throttle, gimbal_deg


def query_values(model, venv, states):
    flat = states.reshape(-1, 6).astype(np.float32)
    norm = venv.normalize_obs(flat)
    obs_t = th.as_tensor(norm, dtype=th.float32, device=model.device)
    with th.no_grad():
        values = model.policy.predict_values(obs_t)
    return values.cpu().numpy().reshape(states.shape[:-1])


def query_potential(env, states):
    flat = states.reshape(-1, 6)
    phis = np.array([env._potential(s) for s in flat])
    return phis.reshape(states.shape[:-1])


# ----------------------------------------------------------------------
# Custom-initial-condition rollout (rollout_episode() in the main file
# always draws a random initial state from the current stage; the
# robustness map needs to start from a SPECIFIC chosen state instead).
# ----------------------------------------------------------------------

def rollout_from_state(model, venv, stage, x0, y0, vx0=0.0, vy0=0.0,
                        theta0=0.0, omega0=0.0):
    raw_env = Rocket2D(stage=stage)
    raw_env.state = np.array([x0, y0, vx0, vy0, theta0, omega0], dtype=np.float64)
    raw_env.prev_potential = raw_env._potential(raw_env.state)
    obs = raw_env.state.astype(np.float32)

    states = [raw_env.state.copy()]
    actions = []
    outcome, quality = None, None
    done = False
    while not done:
        norm_obs = venv.normalize_obs(obs[None, :])[0]
        action, _ = model.predict(norm_obs, deterministic=True)
        obs, reward, terminated, truncated, info = raw_env.step(action)
        states.append(raw_env.state.copy())
        actions.append(np.array(action, dtype=np.float64))
        done = terminated or truncated
        if done:
            outcome = info.get("outcome")
            quality = info.get("quality", np.nan)
    return np.array(states), np.array(actions), outcome, quality


# ----------------------------------------------------------------------
# 1) Action-slice heatmaps
# ----------------------------------------------------------------------

def plot_action_slices(model, venv, env):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    # (a) throttle vs. (altitude, vertical speed) -- braking profile
    fixed = dict(x=0, y=0, vx=0, vy=0, theta=0, omega=0)
    y_grid = np.linspace(0, env.world_height, 60)
    vy_grid = np.linspace(-15, 2, 60)
    states, G_y, G_vy = make_grid_states(fixed, "y", y_grid, "vy", vy_grid)
    actions = query_actions(model, venv, states)
    throttle, _ = actions_to_physical(actions, env)
    ax = axes[0, 0]
    im = ax.pcolormesh(G_vy, G_y, throttle, shading="auto", cmap="inferno", vmin=0, vmax=1)
    ax.set_xlabel("vertical speed vy (m/s)")
    ax.set_ylabel("altitude y (m)")
    ax.set_title("Throttle vs. (altitude, vertical speed)\n[braking profile; x=vx=theta=omega=0]")
    fig.colorbar(im, ax=ax, label="throttle (0-1)")

    # (b) gimbal vs. (x, vx) -- lateral correction, at a representative altitude/descent
    mid_y = float(np.mean(env.DEFAULT_STAGES[env.stage]["y_range"]))
    mid_vy = float(np.mean(env.DEFAULT_STAGES[env.stage]["vy_range"]))
    fixed = dict(x=0, y=mid_y, vx=0, vy=mid_vy, theta=0, omega=0)
    x_grid = np.linspace(-env.world_width * 0.3, env.world_width * 0.3, 60)
    vx_grid = np.linspace(-5, 5, 60)
    states, G_x, G_vx = make_grid_states(fixed, "x", x_grid, "vx", vx_grid)
    actions = query_actions(model, venv, states)
    _, gimbal_deg = actions_to_physical(actions, env)
    ax = axes[0, 1]
    lim = np.degrees(env.max_gimbal)
    im = ax.pcolormesh(G_vx, G_x, gimbal_deg, shading="auto", cmap="coolwarm",
                        vmin=-lim, vmax=lim)
    ax.set_xlabel("lateral speed vx (m/s)")
    ax.set_ylabel("lateral offset x (m)")
    ax.set_title(f"Gimbal vs. (x, vx)\n[y={mid_y:.0f} m, vy={mid_vy:.1f} m/s, theta=omega=0]")
    fig.colorbar(im, ax=ax, label="gimbal (deg)")

    # (c) gimbal vs. (theta, omega) -- attitude damping
    fixed = dict(x=0, y=mid_y, vx=0, vy=mid_vy, theta=0, omega=0)
    theta_grid = np.radians(np.linspace(-30, 30, 60))
    omega_grid = np.linspace(-2, 2, 60)
    states, G_th, G_om = make_grid_states(fixed, "theta", theta_grid, "omega", omega_grid)
    actions = query_actions(model, venv, states)
    _, gimbal_deg = actions_to_physical(actions, env)
    ax = axes[1, 0]
    im = ax.pcolormesh(G_om, np.degrees(G_th), gimbal_deg, shading="auto",
                        cmap="coolwarm", vmin=-lim, vmax=lim)
    ax.set_xlabel("angular velocity omega (rad/s)")
    ax.set_ylabel("tilt angle theta (deg)")
    ax.set_title(f"Gimbal vs. (theta, omega)\n[x=vx=0, y={mid_y:.0f} m, vy={mid_vy:.1f} m/s]")
    fig.colorbar(im, ax=ax, label="gimbal (deg)")

    # (d) throttle vs. (x, y) -- spatial throttle map
    fixed = dict(x=0, y=0, vx=0, vy=0, theta=0, omega=0)
    x_grid2 = np.linspace(-env.world_width * 0.5, env.world_width * 0.5, 60)
    y_grid2 = np.linspace(0, env.world_height, 60)
    states, G_y2, G_x2 = make_grid_states(fixed, "y", y_grid2, "x", x_grid2)
    actions = query_actions(model, venv, states)
    throttle2, _ = actions_to_physical(actions, env)
    ax = axes[1, 1]
    im = ax.pcolormesh(G_x2, G_y2, throttle2, shading="auto", cmap="inferno", vmin=0, vmax=1)
    ax.set_xlabel("lateral position x (m)")
    ax.set_ylabel("altitude y (m)")
    ax.set_title("Throttle vs. (x, y)\n[vx=vy=theta=omega=0]")
    fig.colorbar(im, ax=ax, label="throttle (0-1)")

    fig.suptitle("Action slices for the final trained policy (seed 0)", y=1.02)
    savefig(fig, "action_slices.png")


# ----------------------------------------------------------------------
# 2) Value function vs. hand-designed potential
# ----------------------------------------------------------------------

def plot_value_vs_potential(model, venv, env):
    fixed = dict(x=0, y=0, vx=0, vy=0, theta=0, omega=0)
    y_grid = np.linspace(0, env.world_height, 60)
    vy_grid = np.linspace(-15, 2, 60)
    states, G_y, G_vy = make_grid_states(fixed, "y", y_grid, "vy", vy_grid)

    V = query_values(model, venv, states)
    Phi = query_potential(env, states)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    im = ax.pcolormesh(G_vy, G_y, V, shading="auto", cmap="viridis")
    ax.set_xlabel("vy (m/s)"); ax.set_ylabel("y (m)")
    ax.set_title("Learned critic V(s)")
    fig.colorbar(im, ax=ax)

    ax = axes[1]
    im = ax.pcolormesh(G_vy, G_y, Phi, shading="auto", cmap="viridis")
    ax.set_xlabel("vy (m/s)"); ax.set_ylabel("y (m)")
    ax.set_title("Hand-designed potential Phi(s)")
    fig.colorbar(im, ax=ax)

    # scatter over states pulled from real rollouts, across all 4 stages
    all_states = []
    for stage in range(len(Rocket2D.DEFAULT_STAGES)):
        for _ in range(8):
            traj_states, _, _ = base.rollout_episode(model, venv, stage=stage)
            all_states.append(traj_states)
    all_states = np.concatenate(all_states, axis=0).astype(np.float64)

    V_flat = query_values(model, venv, all_states[:, None, :])[:, 0]
    Phi_flat = query_potential(env, all_states[:, None, :])[:, 0]
    corr = np.corrcoef(V_flat, Phi_flat)[0, 1]

    ax = axes[2]
    ax.scatter(Phi_flat, V_flat, s=6, alpha=0.3)
    ax.set_xlabel("Phi(s)")
    ax.set_ylabel("V(s)")
    ax.set_title(f"V(s) vs. Phi(s) over rollout states\n(Pearson r = {corr:.2f})")
    ax.grid(alpha=0.3)

    fig.suptitle("Learned value function vs. hand-designed shaping potential", y=1.03)
    savefig(fig, "value_vs_potential.png")


# ----------------------------------------------------------------------
# 3) Robustness map: initial-condition sweep at the hardest stage
# ----------------------------------------------------------------------

def plot_robustness_map(model, venv, env):
    stage_cfg = Rocket2D.DEFAULT_STAGES[HARDEST_STAGE]
    y0 = float(np.mean(stage_cfg["y_range"]))
    vy_lo, vy_hi = stage_cfg["vy_range"]
    x_half = env.world_width * stage_cfg["x_frac"] * 1.5  # a bit wider than training range

    x0_grid = np.linspace(-x_half, x_half, 15)
    vy0_grid = np.linspace(vy_lo * 1.3, vy_hi * 0.5, 15)  # a bit wider than training range

    outcome_grid = np.empty((len(x0_grid), len(vy0_grid)), dtype=object)
    quality_grid = np.full((len(x0_grid), len(vy0_grid)), np.nan)

    for i, x0 in enumerate(x0_grid):
        for j, vy0 in enumerate(vy0_grid):
            _, _, outcome, quality = rollout_from_state(
                model, venv, HARDEST_STAGE, x0=x0, y0=y0, vy0=vy0)
            outcome_grid[i, j] = outcome
            quality_grid[i, j] = quality if quality is not None else np.nan

    outcomes_present = sorted(set(outcome_grid.flatten()) & set(OUTCOME_COLORS))
    outcome_to_idx = {o: k for k, o in enumerate(outcomes_present)}
    idx_grid = np.vectorize(lambda o: outcome_to_idx.get(o, -1))(outcome_grid).astype(float)

    cmap = ListedColormap([OUTCOME_COLORS[o] for o in outcomes_present])
    bounds = np.arange(-0.5, len(outcomes_present) + 0.5)
    norm = BoundaryNorm(bounds, cmap.N)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    im = ax.pcolormesh(vy0_grid, x0_grid, idx_grid, cmap=cmap, norm=norm, shading="auto")
    ax.set_xlabel("initial vertical speed vy0 (m/s)")
    ax.set_ylabel("initial lateral offset x0 (m)")
    ax.set_title("Outcome by initial condition (hardest stage)")
    cbar = fig.colorbar(im, ax=ax, ticks=range(len(outcomes_present)))
    cbar.ax.set_yticklabels(outcomes_present)

    ax = axes[1]
    im = ax.pcolormesh(vy0_grid, x0_grid, quality_grid, cmap="RdYlGn",
                        vmin=0, vmax=1, shading="auto")
    ax.set_xlabel("initial vertical speed vy0 (m/s)")
    ax.set_ylabel("initial lateral offset x0 (m)")
    ax.set_title("Landing quality by initial condition\n(white = did not land)")
    fig.colorbar(im, ax=ax, label="quality")

    fig.suptitle(f"Robustness map: deterministic rollout per cell, y0={y0:.0f} m", y=1.03)
    savefig(fig, "robustness_map.png")


# ----------------------------------------------------------------------
# 4) Terminal-state distributions
# ----------------------------------------------------------------------

def plot_terminal_distributions(model, venv, n_rollouts=100):
    final_x, final_speed, final_theta_deg, outcomes = [], [], [], []
    for _ in range(n_rollouts):
        states, _, _ = base.rollout_episode(model, venv, stage=HARDEST_STAGE)
        x, y, vx, vy, theta, omega = states[-1]
        final_x.append(x)
        final_speed.append(np.sqrt(vx ** 2 + vy ** 2))
        final_theta_deg.append(np.degrees(theta))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, data, xlabel, ref in zip(
            axes, [final_x, final_speed, final_theta_deg],
            ["landing x (m)", "landing speed (m/s)", "landing |theta| (deg)"],
            [5.0, 2.0, 5.0]):
        ax.hist(data, bins=20, color="tab:blue", alpha=0.75)
        ax.axvline(ref, color="red", linestyle="--", linewidth=1, label="soft-landing threshold")
        ax.axvline(-ref, color="red", linestyle="--", linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Terminal-state distributions over {n_rollouts} rollouts (hardest stage)")
    savefig(fig, "terminal_state_distributions.png")


# ----------------------------------------------------------------------
# 5) Action time series for one representative descent
# ----------------------------------------------------------------------

def plot_action_timeseries(model, venv, env):
    states, actions, _ = base.rollout_episode(model, venv, stage=HARDEST_STAGE)
    throttle, gimbal_deg = actions_to_physical(actions, env)
    t = np.arange(len(actions)) * env.dt

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(t, states[1:, 1], color="tab:blue")
    axes[0].set_ylabel("altitude y (m)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, throttle, color="tab:red")
    axes[1].set_ylabel("throttle (0-1)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t, gimbal_deg, color="tab:green")
    axes[2].set_ylabel("gimbal (deg)")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(alpha=0.3)

    fig.suptitle("Representative descent: altitude, throttle, gimbal vs. time")
    savefig(fig, "action_timeseries.png")


# ----------------------------------------------------------------------
# 6) Example trajectories at each curriculum stage
# ----------------------------------------------------------------------

def plot_trajectories_by_stage(model, venv, env, n_per_stage=5):
    n_stages = len(Rocket2D.DEFAULT_STAGES)
    fig, axes = plt.subplots(1, n_stages, figsize=(4 * n_stages, 6), sharey=True)
    for stage, ax in enumerate(axes):
        for _ in range(n_per_stage):
            states, _, _ = base.rollout_episode(model, venv, stage=stage)
            ax.plot(states[:, 0], states[:, 1], alpha=0.8)
        ax.scatter([0], [0], color="green", marker="x", s=80)
        ax.set_xlim(-env.world_width, env.world_width)
        ax.set_title(f"Stage {stage}")
        ax.set_xlabel("x (m)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("y (m, altitude)")
    fig.suptitle(f"Example trajectories per curriculum stage ({n_per_stage} rollouts each)")
    savefig(fig, "trajectories_by_stage.png")


def main():
    model, venv, env = load_final_policy()
    plot_action_slices(model, venv, env)
    plot_value_vs_potential(model, venv, env)
    plot_robustness_map(model, venv, env)
    plot_terminal_distributions(model, venv)
    plot_action_timeseries(model, venv, env)
    plot_trajectories_by_stage(model, venv, env)
    print("\nAll solution-analysis figures saved under figures/solution_analysis/")


if __name__ == "__main__":
    main()
