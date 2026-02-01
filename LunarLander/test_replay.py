import numpy as np
from LunarLander.replay import ReplayBuffer

def test_replay_synthetic():
    obs_dim = 8
    capacity = 5
    buf = ReplayBuffer(capacity=capacity, obs_dim=obs_dim)
    rng = np.random.default_rng(0)

    # push fewer than capacity
    for i in range(3):
        s  = rng.normal(size=(obs_dim,)).astype(np.float32)
        a  = int(rng.integers(0, 4))
        r  = float(rng.normal())
        s2 = rng.normal(size=(obs_dim,)).astype(np.float32)
        done = float(rng.integers(0, 2))  # 0.0 or 1.0

        buf.push(s, a, r, s2, done)

    print("len after 3 pushes:", len(buf))
    batch = buf.sample(batch_size=2, rng=rng)

    # Shape checks
    assert batch.states.shape == (2, obs_dim)
    assert batch.next_states.shape == (2, obs_dim)
    assert batch.actions.shape == (2,)
    assert batch.rewards.shape == (2,)
    assert batch.dones.shape == (2,)

    # Dtype checks
    assert batch.states.dtype == np.float32
    assert batch.next_states.dtype == np.float32
    assert batch.actions.dtype == np.int64
    assert batch.rewards.dtype == np.float32
    assert batch.dones.dtype == np.float32

    print("PASS: basic shape/dtype checks")

    # push beyond capacity to test overwrite (wrap-around)
    for i in range(10):
        s  = np.full((obs_dim,), i, dtype=np.float32)
        a  = i % 4
        r  = float(i)
        s2 = np.full((obs_dim,), i + 0.5, dtype=np.float32)
        done = float(i % 2)
        buf.push(s, a, r, s2, done)

    print("len after overwrite pushes:", len(buf))
    assert len(buf) == capacity, "Buffer size should cap at capacity"
    batch2 = buf.sample(batch_size=capacity, rng=rng)
    print("Sampled rewards (should be from recent pushes):", batch2.rewards)

    print("PASS: overwrite / wrap-around sanity check")

if __name__ == "__main__":
    test_replay_synthetic()
