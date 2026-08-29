"""
2D Rocket Landing Environment (Thrust Vector Control)
=======================================================

State  (observation): [x, y, vx, vy, theta, omega]   (6D)
Action                : [throttle_cmd, gimbal_cmd] in [-1, 1]^2
    throttle_cmd -> mapped to real throttle in [min_throttle, 1.0]
    gimbal_cmd   -> mapped to real gimbal angle in [-max_gimbal, +max_gimbal]

Physics: rigid body with 3 DoF (x, y, theta), thrust applied at the base
of the rocket, offset from the center of mass by `thrust_arm`, so a
nonzero gimbal angle produces both a lateral force AND a torque.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from collections import deque

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.results_plotter import load_results, ts2xy


# ----------------------------------------------------------------------
# 1) ENVIRONMENT
# ----------------------------------------------------------------------

class Rocket2D(gym.Env):
    """
    2D rigid-body rocket with a single gimballed engine at its base.

    Coordinate system: x = lateral position (0 = pad center), y = altitude
    (0 = ground). theta = tilt angle from vertical (0 = upright), positive
    = tilted toward +x. omega = angular velocity.

    Curriculum: reset() draws x and y from ranges set by `set_stage()`
    (or the constructor defaults). Call set_stage() between training
    stages to widen the ranges as the policy improves.
    """

    # Default curriculum: (y_low, y_high), x_range_frac (fraction of
    # world_width/2 that x is drawn from), vy_range (m/s, already
    # descending -- scaled a bit with altitude so higher stages don't
    # start with unrealistically small speeds)
    DEFAULT_STAGES = [
        dict(y_range=(50.0, 90.0),   x_frac=0.05, vy_range=(-6.0, -3.0)),
        dict(y_range=(90.0, 160.0),  x_frac=0.10, vy_range=(-9.0, -4.0)),
        dict(y_range=(140.0, 250.0), x_frac=0.20, vy_range=(-12.0, -5.0)),
        dict(y_range=(200.0, 350.0), x_frac=0.30, vy_range=(-15.0, -5.0)),
    ]

    # Default weights for the potential-shaping function Phi(s) (see
    # _potential() below). Exposed here (rather than as literals inside
    # _potential) so they can be overridden from the constructor / CLI for
    # a sensitivity sweep, without changing what a default Rocket2D() does.
    DEFAULT_POTENTIAL_WEIGHTS = dict(
        w_distance=0.3,
        w_velocity_base=0.2, w_velocity_alt=0.8,
        w_angle_base=0.2, w_angle_alt=1.2,
        w_omega=0.05,
    )

    def __init__(self,
                 world_width=200.0, world_height=400.0,
                 mass=35_000.0,                # kg, constant for now
                 moment_of_inertia=4.69e6,      # kg*m^2, cylinder approx
                 thrust_max=845_000.0,          # N, sea-level thrust
                 min_throttle=0.3,              # engines can't throttle below this
                 max_gimbal_deg=7.0,            # deg
                 thrust_arm=16.0,               # m, CoM to engine distance
                 g=9.81,
                 dt=0.1,
                 max_steps=600,
                 stage=0,
                 potential_weights=None,        # dict overriding any subset
                                                 # of DEFAULT_POTENTIAL_WEIGHTS
                 gamma_shaping=0.99,            # should match the agent's gamma
                 verbose_prints=False):
        super().__init__()
        # Diagnostics-only change: per-episode print() calls now flood
        # stdout across hundreds of thousands of training steps. Default to
        # off; LandingStatsCallback (added below) gives periodic aggregated
        # stats instead. Flip this on for a single debug rollout.
        self.verbose_prints = verbose_prints

        self.world_width = world_width
        self.world_height = world_height
        self.mass = mass
        self.I = moment_of_inertia
        self.thrust_max = thrust_max
        self.min_throttle = min_throttle
        self.max_gimbal = np.radians(max_gimbal_deg)
        self.thrust_arm = thrust_arm
        self.g = g
        self.dt = dt
        self.max_steps = max_steps

        # --- observation: [x, y, vx, vy, theta, omega] ---
        high = np.array([world_width, world_height, 50.0, 50.0, np.pi, 5.0],
                         dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        # --- action: [throttle_cmd, gimbal_cmd], both in [-1, 1] ---
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.prev_action = np.zeros(2)

        self.state = None
        self.steps_taken = 0
        self.prev_potential = 0.0

        self.set_stage(stage)

        self.potential_weights = dict(self.DEFAULT_POTENTIAL_WEIGHTS)
        if potential_weights:
            self.potential_weights.update(potential_weights)

        self.gamma_shaping = gamma_shaping  # should match the agent's gamma

    def set_stage(self, stage):
        """Select a curriculum stage (index into DEFAULT_STAGES, or a
        custom dict with the same keys). Call this between calls to
        model.learn(...) to progress the curriculum."""
        if isinstance(stage, dict):
            cfg = stage
        else:
            stage = int(np.clip(stage, 0, len(self.DEFAULT_STAGES) - 1))
            cfg = self.DEFAULT_STAGES[stage]
        self.stage = stage
        self.y_range = cfg["y_range"]
        self.x_frac = cfg["x_frac"]
        self.vy_range = cfg["vy_range"]

    def _potential(self, state):
        """Phi(s): higher (less negative) = closer to a good landing.
        Same functional form as the old per-step penalties, just reused
        as a potential rather than summed directly into the reward."""
        x, y, vx, vy, theta, omega = state
        w = self.potential_weights
        altitude_factor = np.clip(1.0 - y / 100.0, 0.0, 1.0)
        norm_distance = abs(x) / self.world_width + abs(y) / self.world_height
        norm_velocity = abs(vx) / 10.0 + abs(vy) / 10.0

        phi = -(w["w_distance"] * norm_distance
                + (w["w_velocity_base"] + w["w_velocity_alt"] * altitude_factor) * norm_velocity
                + (w["w_angle_base"] + w["w_angle_alt"] * altitude_factor) * abs(theta)
                + w["w_omega"] * abs(omega))
        return phi

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        x_half_range = self.world_width * self.x_frac
        x = self.np_random.uniform(-x_half_range, x_half_range)
        y = self.np_random.uniform(*self.y_range)
        vx = self.np_random.uniform(-3.0, 3.0)
        vy = self.np_random.uniform(*self.vy_range)
        theta = self.np_random.uniform(-5*np.pi/180,5*np.pi/180)   # was 0.0
        omega = 0.0

        self.state = np.array([x, y, vx, vy, theta, omega], dtype=np.float64)
        self.steps_taken = 0
        self.prev_potential = self._potential(self.state)

        self.prev_action = np.zeros(2)

        return self.state.astype(np.float32), {}

    def step(self, action):
        x, y, vx, vy, theta, omega = self.state

        # --- map normalized action -> physical throttle & gimbal ---
        throttle_cmd, gimbal_cmd = np.clip(action, -1.0, 1.0)
        throttle = self.min_throttle + (throttle_cmd + 1.0) / 2.0 * (1.0 - self.min_throttle)
        thrust = throttle * self.thrust_max
        gimbal = gimbal_cmd * self.max_gimbal   # radians
        clipped_action = np.array([throttle_cmd, gimbal_cmd])

        # --- forces & torque ---
        thrust_x = thrust * np.sin(theta + gimbal)
        thrust_y = thrust * np.cos(theta + gimbal)
        torque = -thrust * np.sin(gimbal) * self.thrust_arm

        ax = thrust_x / self.mass
        ay = thrust_y / self.mass - self.g
        alpha = torque / self.I

        # --- semi-implicit Euler integration ---
        vx += ax * self.dt
        vy += ay * self.dt
        omega += alpha * self.dt

        x += vx * self.dt
        y += vy * self.dt
        theta += omega * self.dt

        self.state = np.array([x, y, vx, vy, theta, omega], dtype=np.float64)
        self.steps_taken += 1

        # --- potential-based shaping reward ---
        # reward = gamma*Phi(s') - Phi(s): positive whenever the rocket
        # ends the step in a "better" state than it started in (closer,
        # slower, more upright), regardless of the absolute penalty
        # scale. Because this telescopes over a trajectory, it cannot be
        # gamed by ending the episode early -- the sum of shaping reward
        # over any path between two potentials is fixed, so darting out
        # of bounds to "cash out" a smaller total penalty no longer works.
        new_potential = self._potential(self.state)
        reward = self.gamma_shaping * new_potential - self.prev_potential
        self.prev_potential = new_potential

        # --- control smoothness penalty ---
        reward -= 0.02 * np.sum((clipped_action - self.prev_action) ** 2)
        self.prev_action = clipped_action.copy()

        terminated = False
        truncated = False

        touched_ground = y <= 0.0
        out_of_bounds = abs(x) > self.world_width or y > self.world_height
        too_tilted = abs(theta) >= np.pi / 2.0


        if touched_ground:
            speed = np.sqrt(vx ** 2 + vy ** 2)

            # --- continuous, bell-shaped landing quality ---
            # Gaussian in a weighted sum of squared, normalized errors: peaks
            # at exactly x=0, speed=0, theta=0 (quality=1) and decays smoothly
            # in every direction, with no clip and no cliff anywhere. The
            # divisors set the "scale" at which each error starts to bite
            dist_err = (abs(x) / (self.world_width/5)) ** 2
            vel_err = (speed / 7.0) ** 2
            angle_err = (theta / np.radians(20.0)) ** 2

            quality = np.exp(-(dist_err + vel_err + angle_err))

            # maps quality in [0,1] to reward in [-25, +50]
            reward += -25.0 + 75.0 * quality

            # --- classification for diagnostics;
            soft_landing = (abs(x) < 5.0 and abs(vx) < 1.0 and abs(vy) < 2.0
                            and abs(theta) < np.radians(5.0))
            if soft_landing:
                reward += 25
                outcome = "soft_landing"
            elif abs(theta) < np.radians(5.0):
                outcome = "hard_landing"
            else:
                outcome = "crash"

            if self.verbose_prints:
                label = {"soft_landing": "Soft landiiiiing", "hard_landing": "Hard landing",
                          "crash": "Crash"}[outcome]
                print(f"{label} | |x|={abs(x):.2f} m, |vx|={abs(vx):.2f} m/s, "
                      f"|vy|={abs(vy):.2f} m/s, |theta|={np.degrees(abs(theta)):.2f}° "
                      f"| quality={quality:.3f}")
            terminated = True

        elif out_of_bounds:
            reward -= 100.0
            terminated = True
            outcome = "out_of_bounds"
            quality = None
            if self.verbose_prints:
                print("Out of bounds")

        elif too_tilted:
            reward -= 75.0
            terminated = True
            outcome = "too_tilted"
            quality = None
            if self.verbose_prints:
                print("Too Tilted")

        elif self.steps_taken >= self.max_steps:
            reward -= 110.0
            truncated = True
            outcome = "timeout"
            quality = None
            if self.verbose_prints:
                print("Timeout")
        else:
            outcome = "in_progress"
            quality = None

        info = {"outcome": outcome}
        if quality is not None:
            info["quality"] = quality

        return self.state.astype(np.float32), reward, terminated, truncated, info


# ----------------------------------------------------------------------
# 2) AGENT
# ----------------------------------------------------------------------

def build_agent(env, gamma=0.99, ent_coef=0.005, learning_rate=3e-4,
                 clip_range=0.2, seed=None, verbose=1):
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=0.95,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        ent_coef=ent_coef,
        clip_range=clip_range,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=seed,
        verbose=verbose,
    )
    return model


# ----------------------------------------------------------------------
# 2.5) DIAGNOSTICS
# ----------------------------------------------------------------------

class LandingStatsCallback(BaseCallback):
    """Tracks landing outcomes (soft_landing / hard_landing / crash /
    out_of_bounds / too_tilted / timeout) over a rolling window of recent
    episodes, using the structured `info["outcome"]` that Rocket2D.step()
    now returns"""

    def __init__(self, window=50, print_freq=20, stage_label="", verbose=0,
                 record_history=False):
        super().__init__(verbose)
        self.window = window
        self.print_freq = print_freq
        self.stage_label = stage_label
        self.outcomes = deque(maxlen=window)
        self.qualities = deque(maxlen=window)
        self.episode_count = 0
        # Optional: keep every episode (not just the rolling window), for
        # post-hoc "learning effect" plots across a full training run.
        # Off by default so plain interactive use is unaffected.
        self.record_history = record_history
        self.history = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            outcome = info.get("outcome")
            if outcome in ("soft_landing", "hard_landing", "crash",
                           "out_of_bounds", "too_tilted", "timeout"):
                self.episode_count += 1
                self.outcomes.append(outcome)
                if "quality" in info:
                    self.qualities.append(info["quality"])

                if self.record_history:
                    ep_reward = info["episode"]["r"] if "episode" in info else None
                    self.history.append(dict(
                        timestep=self.num_timesteps,
                        episode=self.episode_count,
                        outcome=outcome,
                        quality=info.get("quality", None),
                        episode_reward=ep_reward,
                    ))

                if self.episode_count % self.print_freq == 0:
                    tally = {k: self.outcomes.count(k) / len(self.outcomes)
                              for k in set(self.outcomes)}
                    mean_q = np.mean(self.qualities) if self.qualities else float("nan")
                    print(f"[{self.stage_label}] episodes={self.episode_count} "
                          f"tally={ {k: round(v, 2) for k, v in tally.items()} } "
                          f"mean_quality={mean_q:.3f}")
        return True

    def save_history_csv(self, path, mode="w"):
        """Append/write the full per-episode history to a CSV. Called with
        mode='a' across stages by train() so one file covers the whole
        curriculum run, not just the last stage."""
        import csv
        import os
        write_header = mode == "w" or not os.path.exists(path)
        with open(path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["timestep", "episode", "outcome",
                                                      "quality", "episode_reward"])
            if write_header:
                writer.writeheader()
            writer.writerows(self.history)


# ----------------------------------------------------------------------
# 3) TRAINING LOOP (curriculum across stages)
# ----------------------------------------------------------------------

def make_vec_env(stage=0, log_dir=None, potential_weights=None,
                  gamma_shaping=0.99, seed=None):
    """Wrap the env in Monitor + VecNormalize.This helps the PPO and value function learning"""
    def _make():
        env = Rocket2D(stage=stage, potential_weights=potential_weights,
                        gamma_shaping=gamma_shaping)
        if log_dir is not None:
            env = Monitor(env, log_dir)
        return env
    venv = DummyVecEnv([_make])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    if seed is not None:
        venv.seed(seed)
    return venv


def train(stage_timesteps=(150_000, 150_000, 150_000, 200_000),
          stage_defs=None,
          log_dir="/tmp/ppo_rocket_log",
          potential_weights=None,
          gamma_shaping=0.99,
          gamma=0.99,
          ent_coef=0.005,
          learning_rate=3e-4,
          clip_range=0.2,
          seed=None,
          save_dir=None,
          record_history=False,
          verbose=1):
    """Trains through the curriculum stages in order, keeping the same
    model/optimizer state across stages (reset_num_timesteps=False).

    stage_defs: optional list, same length as stage_timesteps, of either
        DEFAULT_STAGES indices or custom stage dicts (see set_stage()).
        None (default) uses indices 0, 1, ..., len(stage_timesteps)-1, i.e.
        the original behaviour.
    save_dir: if given, saves model.zip, vecnormalize.pkl, and (if
        record_history=True) episode_history.csv there at the end of
        training. A VecNormalize-wrapped policy is not meaningful without
        its matching running mean/std, so the two are always saved
        together.
    """
    import os
    os.makedirs(log_dir, exist_ok=True)

    first_stage = stage_defs[0] if stage_defs is not None else 0
    venv = make_vec_env(stage=first_stage, log_dir=log_dir,
                         potential_weights=potential_weights,
                         gamma_shaping=gamma_shaping, seed=seed)
    model = build_agent(venv, gamma=gamma, ent_coef=ent_coef,
                         learning_rate=learning_rate, clip_range=clip_range,
                         seed=seed, verbose=verbose)

    history_csv_path = os.path.join(save_dir, "episode_history.csv") if (save_dir and record_history) else None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i, timesteps in enumerate(stage_timesteps):
        stage_value = stage_defs[i] if stage_defs is not None else i
        venv.env_method("set_stage", stage_value)
        model.set_env(venv)
        callback = LandingStatsCallback(stage_label=f"stage {i}",
                                         record_history=record_history)
        model.learn(total_timesteps=timesteps, reset_num_timesteps=False,
                    callback=callback)
        print(f"--- finished stage {i} ({timesteps} steps, "
              f"stage_value={stage_value}) ---")
        if history_csv_path is not None:
            callback.save_history_csv(history_csv_path, mode="w" if i == 0 else "a")

    if save_dir:
        model.save(os.path.join(save_dir, "model.zip"))
        venv.save(os.path.join(save_dir, "vecnormalize.pkl"))
        print(f"Saved model + VecNormalize stats to {save_dir}")

    return model, venv, log_dir


def load_trained(save_dir, stage=0):
    """Reload a (model, venv) pair saved by train(save_dir=...). A fresh
    env is built at the requested stage (defaults to the easiest one),
    the potential_weights / gamma_shaping used during training are NOT
    restored here, since they only affect the reward calculation, not the
    physics or the policy's behaviour; rollouts are identical without
    them. Pass them explicitly if you specifically need the reward value
    itself to match the training configuration."""
    import os
    venv = make_vec_env(stage=stage)
    venv = VecNormalize.load(os.path.join(save_dir, "vecnormalize.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(save_dir, "model.zip"))
    return model, venv


# ----------------------------------------------------------------------
# 4) VISUALISATION
# ----------------------------------------------------------------------

def plot_learning_curve(log_dir, save_path="rocket_learning_curve.png"):
    x, y = ts2xy(load_results(log_dir), "timesteps")
    window = 20
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, y, alpha=0.3, label="episode reward")
    if len(y) >= window:
        rolling = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], rolling, color="red", linewidth=2,
                 label=f"{window}-episode rolling avg")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Episode reward")
    ax.set_title("PPO learning curve -- Rocket2D")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved learning curve to {save_path}")


def rollout_episode(model, venv, stage=None, deterministic=True):
    """Run one episode with the trained policy on a fresh (unnormalized)
    raw env for plotting, but push observations through the *trained*
    VecNormalize stats so the policy sees what it expects."""
    raw_env = Rocket2D(stage=stage if stage is not None else venv.env_method("get_wrapper_attr", "stage")[0])
    obs, _ = raw_env.reset()
    states = [raw_env.state.copy()]
    actions = []
    done = False
    while not done:
        norm_obs = venv.normalize_obs(obs[None, :])[0]
        action, _ = model.predict(norm_obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = raw_env.step(action)
        states.append(raw_env.state.copy())
        actions.append(np.array(action, dtype=np.float64))
        done = terminated or truncated
    return np.array(states), np.array(actions), raw_env


def plot_trajectories(model, venv, n_episodes=5, stage=None,
                       save_path="rocket_trajectories.png"):
    fig, ax = plt.subplots(figsize=(6, 8))
    env = None
    for _ in range(n_episodes):
        states, actions, env = rollout_episode(model, venv, stage=stage)
        ax.plot(states[:, 0], states[:, 1], alpha=0.8)
    ax.scatter([0], [0], color="green", marker="x", s=100, label="pad")
    ax.set_xlim(-env.world_width, env.world_width)
    ax.set_ylim(0, env.world_height)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m, altitude)")
    ax.set_title(f"Rocket2D trajectories ({n_episodes} episodes)")
    ax.legend()
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved trajectories to {save_path}")


def animate_landing(model, venv, stage=None, rocket_length=40.0,
                     save_path="rocket_animation.gif"):
    from matplotlib.animation import PillowWriter

    states, actions, env = rollout_episode(model, venv, stage=stage)
    actions = np.vstack([np.zeros((1, 2)), actions])

    fig, ax = plt.subplots(figsize=(5, 8))
    ax.set_xlim(-env.world_width * 0.5, env.world_width * 0.5)
    ax.set_ylim(0, env.world_height)
    ax.set_aspect("equal")
    ax.axhline(0, color="saddlebrown", linewidth=3)
    ax.scatter([0], [0], color="green", marker="x", s=100, zorder=5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m, altitude)")

    line, = ax.plot([], [], color="tab:blue", linewidth=4, zorder=3)
    flame, = ax.plot([], [], color="orangered", linewidth=2, zorder=2)

    max_flame_length = rocket_length * 0.6

    def init():
        line.set_data([], [])
        flame.set_data([], [])
        return line, flame

    def update(frame):
        x, y, vx, vy, theta, omega = states[frame]
        throttle_cmd, gimbal_cmd = actions[frame]

        base_offset = 0.0
        top_offset = rocket_length

        dx_base = base_offset * np.sin(theta)
        dy_base = base_offset * np.cos(theta)
        dx_top = top_offset * np.sin(theta)
        dy_top = top_offset * np.cos(theta)

        base = (x - dx_base, y - dy_base)
        top = (x + dx_top, y + dy_top)
        line.set_data([base[0], top[0]], [base[1], top[1]])

        throttle = env.min_throttle + (throttle_cmd + 1.0) / 2.0 * (1.0 - env.min_throttle)
        gimbal = gimbal_cmd * env.max_gimbal
        flame_length = max_flame_length * throttle
        flame_angle = theta + gimbal
        fdx = flame_length * np.sin(flame_angle)
        fdy = flame_length * np.cos(flame_angle)
        flame.set_data([base[0], base[0] - fdx], [base[1], base[1] - fdy])

        return line, flame

    anim = FuncAnimation(fig, update, frames=len(states), init_func=init,
                          blit=False, interval=30)
    anim.save(save_path, writer=PillowWriter(fps=25))
    plt.close(fig)
    print(f"Saved landing animation ({len(states)} steps) to {save_path}")
    return states, actions


# ----------------------------------------------------------------------
# 5) MAIN
# ----------------------------------------------------------------------

MAIN_BLOCK_STAGE_TIMESTEPS = (250_000, 150_000, 150_000, 200_000)


def resolve_curriculum(curriculum, stage_timesteps):
    """Turns the curriculum choice + the given per-stage timesteps into
    the (stage_defs, stage_timesteps) pair actually passed to train().
    stage_timesteps is expected to have one entry per DEFAULT_STAGES stage
    (4, for the default curriculum) EXCEPT for 'no_curriculum', where only
    the total is used."""
    n_stages = len(Rocket2D.DEFAULT_STAGES)
    hardest = n_stages - 1
    total = sum(stage_timesteps)

    if curriculum == "default":
        return None, tuple(stage_timesteps)
    elif curriculum == "no_curriculum":
        return [hardest], (total,)
    elif curriculum == "reversed":
        return list(range(hardest, -1, -1)), tuple(stage_timesteps)
    elif curriculum == "front_loaded":
        fracs = (0.55, 0.20, 0.15, 0.10)
        return None, tuple(int(round(total * f)) for f in fracs)
    elif curriculum == "back_loaded":
        fracs = (0.10, 0.15, 0.20, 0.55)
        return None, tuple(int(round(total * f)) for f in fracs)
    else:
        raise ValueError(f"Unknown curriculum '{curriculum}'")


if __name__ == "__main__":
    import argparse
    import json
    import os
    import time

    parser = argparse.ArgumentParser(description="Train the Rocket2D PPO agent.")

    parser.add_argument("--stage-timesteps", type=str,
                         default=",".join(str(t) for t in MAIN_BLOCK_STAGE_TIMESTEPS),
                         help="Comma-separated per-stage timesteps, e.g. "
                              "'250000,150000,150000,200000'. For "
                              "--curriculum no_curriculum only the sum is used.")
    parser.add_argument("--curriculum", type=str, default="default",
                         choices=["default", "no_curriculum", "reversed",
                                  "front_loaded", "back_loaded"],
                         help="Curriculum structure. 'default' = the original "
                              "easy-to-hard staged curriculum.")

    parser.add_argument("--gamma", type=float, default=0.99,
                         help="PPO agent discount factor.")
    parser.add_argument("--gamma-shaping", type=float, default=0.99,
                         help="Discount used inside the potential-based reward "
                              "shaping. Should match --gamma for the shaping's "
                              "policy-invariance guarantee to hold.")
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None,
                         help="If omitted, training is unseeded (matches the "
                              "original script's behaviour).")

    parser.add_argument("--w-distance", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_distance"])
    parser.add_argument("--w-velocity-base", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_velocity_base"])
    parser.add_argument("--w-velocity-alt", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_velocity_alt"])
    parser.add_argument("--w-angle-base", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_angle_base"])
    parser.add_argument("--w-angle-alt", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_angle_alt"])
    parser.add_argument("--w-omega", type=float,
                         default=Rocket2D.DEFAULT_POTENTIAL_WEIGHTS["w_omega"])

    parser.add_argument("--log-dir", type=str, default="/tmp/ppo_rocket_log",
                         help="Where SB3's Monitor CSV logs go (used by "
                              "plot_learning_curve).")
    parser.add_argument("--save-dir", type=str, default=None,
                         help="If given, saves model.zip + vecnormalize.pkl "
                              "(+ episode_history.csv if --record-history) here.")
    parser.add_argument("--record-history", action="store_true",
                         help="Log every episode's outcome/quality/timestep to "
                              "episode_history.csv under --save-dir, for later "
                              "sweep analysis. Off by default.")
    parser.add_argument("--skip-plots", action="store_true",
                         help="Skip the learning-curve/trajectory/animation "
                              "plots at the end (used by sweep scripts for speed).")
    parser.add_argument("--n-eval-episodes", type=int, default=5)
    parser.add_argument("--verbose", type=int, default=1)

    args = parser.parse_args()

    stage_timesteps = tuple(int(t) for t in args.stage_timesteps.split(","))
    stage_defs, stage_timesteps = resolve_curriculum(args.curriculum, stage_timesteps)

    potential_weights = dict(
        w_distance=args.w_distance,
        w_velocity_base=args.w_velocity_base, w_velocity_alt=args.w_velocity_alt,
        w_angle_base=args.w_angle_base, w_angle_alt=args.w_angle_alt,
        w_omega=args.w_omega,
    )

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    t0 = time.time()
    model, venv, log_dir = train(
        stage_timesteps=stage_timesteps,
        stage_defs=stage_defs,
        log_dir=args.log_dir,
        potential_weights=potential_weights,
        gamma_shaping=args.gamma_shaping,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        learning_rate=args.learning_rate,
        clip_range=args.clip_range,
        seed=args.seed,
        save_dir=args.save_dir,
        record_history=args.record_history,
        verbose=args.verbose,
    )
    train_time = time.time() - t0
    print(f"--- total training time: {train_time:.1f}s ---")

    if args.save_dir:
        with open(os.path.join(args.save_dir, "config.json"), "w") as f:
            json.dump(dict(vars(args), train_time_sec=train_time,
                            resolved_stage_timesteps=list(stage_timesteps),
                            resolved_stage_defs=stage_defs), f, indent=2)

    if not args.skip_plots:
        plot_learning_curve(log_dir)
        plot_trajectories(model, venv, n_episodes=args.n_eval_episodes)
        animate_landing(model, venv)