# lunar_dqn/agent.py
import numpy as np
import torch

class DQNAgent:
    def __init__(self, q_online: torch.nn.Module, n_actions: int, device: torch.device):
        self.q_online = q_online
        self.n_actions = n_actions
        self.device = device

    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float) -> int:
        # TODO: epsilon-greedy
        # If random < eps -> random action in [0, n_actions)
        # Else -> greedy action from q_online
        ...
        rnd = np.random.random()
        if rnd < eps:
            ac = np.random.randint(self.n_actions)
            return ac
        else:
            ac = self.q_online(obs)
            return int(ac.argmax(dim=1).item())
