import gymnasium as gym
import numpy as np

def run_random_baseline(env_id="LunarLander-v3", episodes=20, seed=0):
    env = gym.make(env_id)
    print(env.action_space)
    print(env.observation_space)


    obs, info = env.reset(seed=seed)

    ep_returns = []
    ep_lengths = []

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = False
        truncated = False

        total_r = 0.0
        steps = 0

        while not (terminated or truncated):
            # TODO: sample a random action from env.action_space
            action = env.action_space.sample()


            # TODO: step the env
            obs, reward, terminated, truncated, info = env.step(action)

            total_r += float(reward)
            steps += 1

        ep_returns.append(total_r)
        ep_lengths.append(steps)
        print(f"ep={ep:03d} return={total_r:8.2f} len={steps:4d}")

    env.close()
    return ep_returns, ep_lengths

if __name__ == "__main__":
    run_random_baseline()
