# scripts/train_dqn.py
import os
import torch

from LunarLander.envs import make_env
from LunarLander.networks import QNetwork
from LunarLander.agent import DQNAgent
from LunarLander.replay import ReplayBuffer
from LunarLander.trainer import TrainConfig, train_dqn


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = TrainConfig(
        env_id="LunarLander-v3",
        seed=0,
        max_episodes=5000,          # real training
        warmup_steps=10_000,       # typical
        buffer_capacity=200_000,
        batch_size=64,
        target_update_every=1_000,
        eps_decay_steps=200_000,
        lr=1e-3,
    )

    obs_dim = 8
    n_actions = 4

    q_online = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)
    q_target = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)

    agent = DQNAgent(q_online=q_online, n_actions=n_actions, device=device)
    replay = ReplayBuffer(capacity=cfg.buffer_capacity, obs_dim=obs_dim)

    def make_env_fn():
        return make_env(env_id=cfg.env_id, seed=cfg.seed)

    returns = train_dqn(
        make_env_fn=make_env_fn,
        agent=agent,
        replay_buffer=replay,
        q_online=q_online,
        q_target=q_target,
        cfg=cfg,
        device=device,
    )

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(q_online.state_dict(), "checkpoints/dqn_lander.pt")
    print("Saved checkpoint to checkpoints/dqn_lander.pt")


if __name__ == "__main__":
    main()
