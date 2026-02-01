# lunar_dqn/networks.py
import numpy as np
import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (obs_dim,) or (B, obs_dim)
        # x can be np.ndarray or torch.Tensor
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)  # preserves dtype if np.float32
        # now x is a torch.Tensor
        dev = next(self.parameters()).device
        x = x.to(dev)
        x = x.float()
        if x.ndim == 1:
            x = x.unsqueeze(0)  # (1, obs_dim)
        return self.net(x)
