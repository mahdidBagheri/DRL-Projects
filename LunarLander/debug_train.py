# scripts/debug_train.py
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
        max_episodes=5,         # small debug run
        warmup_steps=200,       # small so optimize_step triggers quickly
        buffer_capacity=10_000,
        batch_size=64,
        target_update_every=200,
        eps_decay_steps=2_000,
        lr=1e-3,
        seed=0,
    )

    # env factory (trainer calls make_env_fn() once)
    def make_env_fn():
        return make_env(env_id=cfg.env_id, seed=cfg.seed)

    obs_dim = 8
    n_actions = 4

    q_online = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)
    q_target = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)

    agent = DQNAgent(q_online=q_online, n_actions=n_actions, device=device)
    replay = ReplayBuffer(capacity=cfg.buffer_capacity, obs_dim=obs_dim)

    returns = train_dqn(
        make_env_fn=make_env_fn,
        agent=agent,
        replay_buffer=replay,
        q_online=q_online,
        q_target=q_target,
        cfg=cfg,
        device=device,
    )

    print("returns:", returns)

if __name__ == "__main__":
    main()
