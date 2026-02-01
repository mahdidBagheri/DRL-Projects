# scripts/test_agent.py
import numpy as np
import torch

from LunarLander.networks import QNetwork
from LunarLander.agent import DQNAgent

def test_agent_act():
    obs_dim = 8
    n_actions = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Make a network and force it to prefer action 2 by biasing the last layer
    net = QNetwork(obs_dim=obs_dim, n_actions=n_actions).to(device)
    net.eval()
    with torch.no_grad():
        # last layer in our QNetwork is net.net[-1]
        last = net.net[-1]
        last.weight.zero_()
        last.bias.zero_()
        last.bias[2] = 10.0  # make Q(s,2) largest for any input

    agent = DQNAgent(q_online=net, n_actions=n_actions, device=device)

    obs = np.zeros((obs_dim,), dtype=np.float32)

    # 1) eps=0.0 -> always greedy -> should always pick 2
    greedy_actions = [agent.act(obs, eps=0.0) for _ in range(50)]
    print("eps=0 actions:", greedy_actions[:10], "...")
    assert all(a == 2 for a in greedy_actions), "With eps=0, agent should always pick greedy action=2"

    # 2) eps=1.0 -> random -> should produce variety
    random_actions = [agent.act(obs, eps=1.0) for _ in range(200)]
    unique = set(random_actions)
    print("eps=1 unique actions:", unique)
    assert unique.issubset(set(range(n_actions))), "Actions must be within [0, n_actions)"
    assert len(unique) > 1, "With eps=1, expected more than one unique action"

    # 3) eps=0.2 -> mix
    mixed_actions = [agent.act(obs, eps=0.2) for _ in range(200)]
    unique_mixed = set(mixed_actions)
    print("eps=0.2 unique actions:", unique_mixed)
    assert unique_mixed.issubset(set(range(n_actions)))

    print("PASS: agent.act() epsilon-greedy behavior looks correct.")

if __name__ == "__main__":
    test_agent_act()
