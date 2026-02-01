# scripts/eval.py
import os
import numpy as np
import torch

from LunarLander.envs import make_env
from LunarLander.networks import QNetwork
from LunarLander.agent import DQNAgent

def main(
    env_id="LunarLander-v3",
    ckpt_path="checkpoints/dqn_lander.pt",
    video_dir="videos",
    episodes=3,
    seed=0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(video_dir, exist_ok=True)

    obs_dim = 8
    n_actions = 4

    q = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)
    q.load_state_dict(torch.load(ckpt_path, map_location=device))
    q.eval()

    agent = DQNAgent(q_online=q, n_actions=n_actions, device=device)

    env = make_env(
        env_id=env_id,
        seed=seed,
        render_mode="rgb_array",
        record_dir=video_dir,
        record_every=1,   # record every episode
    )

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = False
        truncated = False
        ep_return = 0.0
        steps = 0

        while not (terminated or truncated):
            # greedy policy for evaluation
            a = agent.act(obs, eps=0.0)
            obs, r, terminated, truncated, info = env.step(a)
            ep_return += float(r)
            steps += 1

        print(f"[EVAL] ep={ep:03d} return={ep_return:8.2f} steps={steps}")

    env.close()
    print(f"Videos saved to: {video_dir}")

if __name__ == "__main__":
    main()
