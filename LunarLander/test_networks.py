# scripts/test_networks.py
import numpy as np
import torch

from LunarLander.networks import QNetwork

def test_qnetwork():
    obs_dim = 8
    n_actions = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)
    net.eval()

    # 1) Single observation test
    obs = np.zeros((obs_dim,), dtype=np.float32)          # shape (8,)
    x = torch.from_numpy(obs).to(device).unsqueeze(0)     # -> shape (1, 8)

    with torch.no_grad():
        q = net(x)                                        # expected (1, 4)
    print("Single obs:")
    print(" input shape:", tuple(x.shape), x.dtype)
    print(" output shape:", tuple(q.shape), q.dtype)
    assert q.shape == (1, n_actions)

    # Greedy action: argmax over action dimension
    a = int(torch.argmax(q, dim=1).item())                # dim=1 because shape (B, A)
    print(" greedy action:", a)
    assert 0 <= a < n_actions

    # 2) Batch test
    batch = np.random.randn(32, obs_dim).astype(np.float32)  # shape (32, 8)
    xb = torch.from_numpy(batch).to(device)

    with torch.no_grad():
        qb = net(xb)                                       # expected (32, 4)
    print("\nBatch:")
    print(" input shape:", tuple(xb.shape), xb.dtype)
    print(" output shape:", tuple(qb.shape), qb.dtype)
    assert qb.shape == (32, n_actions)

    # Per-sample greedy actions
    actions = torch.argmax(qb, dim=1)                      # shape (32,)
    print(" actions shape:", tuple(actions.shape))
    assert actions.shape == (32,)

    print("\nPASS: QNetwork shape + greedy action checks.")

if __name__ == "__main__":
    test_qnetwork()
