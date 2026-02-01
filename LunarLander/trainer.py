# lunar_dqn/trainer.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class TrainConfig:
    env_id: str = "LunarLander-v3"
    seed: int = 0

    gamma: float = 0.99
    lr: float = 1e-3

    buffer_capacity: int = 100_000
    batch_size: int = 64
    warmup_steps: int = 5_000          # collect this many transitions before training
    train_every: int = 1               # optimize every N env steps
    target_update_every: int = 1_000   # hard sync target net every N env steps

    max_episodes: int = 50
    max_steps_per_episode: int = 2_000

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 200_000     # linear decay duration in env steps

    grad_clip: Optional[float] = 10.0

    log_every_episodes: int = 1


def linear_epsilon(step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    """Linear schedule from eps_start to eps_end over decay_steps steps."""
    # TODO: implement linear decay (clip to [eps_end, eps_start])
    # Hint:
    frac = min(step / decay_steps, 1.0)
    eps = eps_start + frac*(eps_end - eps_start)
    return eps  # noqa


def optimize_step(
    q_online: torch.nn.Module,
    q_target: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch,  # ReplayBatch with numpy arrays
    gamma: float,
    device: torch.device,
    grad_clip: Optional[float] = 10.0,
) -> float:
    """
    One DQN gradient update.
    Returns loss as python float.
    """
    a = 0
    # ---- TODO 1: convert batch numpy arrays to torch tensors on device ----
    # states      -> float32 tensor (B, obs_dim)
    # actions     -> int64 tensor   (B,)
    # rewards     -> float32 tensor (B,)
    # next_states -> float32 tensor (B, obs_dim)
    # dones       -> float32 tensor (B,)
    # (use torch.from_numpy)
    ...

    states = torch.from_numpy(batch.states).to(device)
    actions = torch.from_numpy(batch.actions).to(device)
    rewards = torch.from_numpy(batch.rewards).to(device)
    next_states = torch.from_numpy(batch.next_states).to(device)
    dones = torch.from_numpy(batch.dones).to(device)

    # ---- TODO 2: compute Q(s,a) from online network ----
    q_values = q_online(states)                 # (B, n_actions)
    # q_values = q_values.squeeze()
    q_sa = q_values.gather(1, actions[:,None])  # (B, 1) then squeeze -> (B,)
    q_sa = q_sa.squeeze()
    ...

    # ---- TODO 3: compute TD target using target network ----
    with torch.no_grad():
        next_q = q_target(next_states)            # (B, n_actions)
        # next_q = next_q.squeeze()
        max_next_q = next_q.max(dim=1).values     # (B,)
        target = rewards + gamma*(1.0 - dones)*max_next_q
    ...

    # ---- TODO 4: loss + backward + step ----
    loss = F.smooth_l1_loss(q_sa, target)   # Huber
    optimizer.zero_grad()
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(q_online.parameters(), grad_clip)
    optimizer.step()

    return float(loss.item())  # noqa


def train_dqn(
    make_env_fn,
    agent,
    replay_buffer,
    q_online: torch.nn.Module,
    q_target: torch.nn.Module,
    cfg: TrainConfig,
    device: torch.device,
):
    """
    Full training loop.
    - make_env_fn: () -> gymnasium env
    - agent: has act(obs, eps) -> int
    - replay_buffer: has push(...) and sample(...)
    """
    # Reproducibility helpers
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = make_env_fn()

    optimizer = torch.optim.Adam(q_online.parameters(), lr=cfg.lr)

    # Make sure target starts equal to online
    q_target.load_state_dict(q_online.state_dict())
    q_target.eval()

    global_step = 0
    returns = []

    for ep in range(cfg.max_episodes):
        obs, info = env.reset(seed=cfg.seed + ep)
        terminated = False
        truncated = False
        ep_return = 0.0
        ep_len = 0

        while not (terminated or truncated):
            # --- epsilon schedule ---
            eps = linear_epsilon(
                global_step,
                cfg.eps_start,
                cfg.eps_end,
                cfg.eps_decay_steps
            )

            # --- select action ---
            action = agent.act(obs, eps=eps)

            # --- env step ---
            next_obs, reward, terminated, truncated, info = env.step(action)

            # --- done flag for DQN target ---
            # Important: treat ONLY terminated as done for bootstrapping,
            # truncated is time-limit and often bootstrapped.
            done = float(terminated)

            # --- store transition ---
            replay_buffer.push(obs, action, reward, next_obs, done)

            obs = next_obs
            ep_return += float(reward)
            ep_len += 1
            global_step += 1

            # --- training step ---
            if len(replay_buffer) >= cfg.warmup_steps and (global_step % cfg.train_every == 0):
                batch = replay_buffer.sample(cfg.batch_size, rng=rng)
                loss_val = optimize_step(
                    q_online=q_online,
                    q_target=q_target,
                    optimizer=optimizer,
                    batch=batch,
                    gamma=cfg.gamma,
                    device=device,
                    grad_clip=cfg.grad_clip,
                )
            else:
                loss_val = None

            # --- target sync ---
            if global_step % cfg.target_update_every == 0:
                q_target.load_state_dict(q_online.state_dict())

            # --- optional episode step cap ---
            if ep_len >= cfg.max_steps_per_episode:
                break

        if ep % 100 == 0:
            os.makedirs("./checkpoints", exist_ok=True)
            torch.save(q_online.state_dict(), "checkpoints/dqn_lander.pt")

        returns.append(ep_return)

        if (ep + 1) % cfg.log_every_episodes == 0:
            ma = np.mean(returns[-10:]) if len(returns) >= 10 else np.mean(returns)
            print(
                f"ep={ep+1:04d} "
                f"return={ep_return:8.2f} "
                f"len={ep_len:4d} "
                f"eps={eps:5.3f} "
                f"loss={'-' if loss_val is None else f'{loss_val:.4f}'} "
                f"ma10={ma:8.2f} "
                f"steps={global_step}"
            )

    env.close()
    return returns
