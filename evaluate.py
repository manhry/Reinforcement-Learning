"""Evaluate a saved Q-table on FrozenLake and print metrics.
Usage:
  python evaluate.py --qtable results/q_table.npy --episodes 1000
"""
import argparse, os, numpy as np, random

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--qtable', type=str, default='results/q_table.npy')
    p.add_argument('--env', type=str, default='FrozenLake-v1')
    p.add_argument('--is_slippery', action='store_true')
    p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--max_steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=123)
    return p.parse_args()

def main():
    args = parse_args()
    try:
        import gymnasium as gym
    except Exception as e:
        print('gymnasium not available. Install via: pip install gymnasium[all]')
        raise

    Q = np.load(args.qtable)
    env = gym.make(args.env, is_slippery=args.is_slippery)
    total_rewards = []
    successes = 0

    for ep in range(args.episodes):
        state, _ = env.reset(seed=args.seed+ep)
        ep_reward = 0
        done = False
        for step in range(args.max_steps):
            action = int(np.argmax(Q[state]))
            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            state = next_state
            if terminated or truncated:
                break
        total_rewards.append(ep_reward)
        if ep_reward>0:
            successes += 1

    avg_reward = sum(total_rewards)/len(total_rewards)
    success_rate = successes / args.episodes
    print(f"Evaluation over {args.episodes} episodes -> avg_reward={avg_reward:.4f}, success_rate={success_rate:.4f}")

if __name__ == '__main__':
    main()
