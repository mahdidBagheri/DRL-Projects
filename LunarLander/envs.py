# lunar_dqn/envs.py
from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import RecordVideo


def make_env(
    env_id: str,
    seed: int = 0,
    render_mode: str | None = None,
    record_dir: str | None = None,
    record_every: int = 1,
):
    """
    Environment factory.

    Training:
      make_env(env_id, seed)   # no rendering, fast

    Evaluation + video:
      make_env(env_id, seed, render_mode="rgb_array", record_dir="videos", record_every=1)
    """
    env = gym.make(env_id, render_mode=render_mode)

    # Seed reset; note that action_space can also be seeded if desired
    env.reset(seed=seed)
    try:
        env.action_space.seed(seed)
    except Exception:
        pass

    if record_dir is not None:
        if render_mode != "rgb_array":
            raise ValueError("For video recording, render_mode must be 'rgb_array'.")

        env = RecordVideo(
            env,
            video_folder=record_dir,
            episode_trigger=lambda ep: (ep % record_every) == 0,
            name_prefix=env_id.replace("-", "_"),
        )

    return env
