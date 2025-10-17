"""Q-learning training script for FrozenLake-v1 (gymnasium).
Usage example (after installing requirements):
  python train_qlearning.py --episodes 10000 --alpha 0.1 --gamma 0.99 --epsilon 1.0 --decay 0.999
Outputs:
  - q_table.npy
  - logs/training_log.csv
  - plots/training_curve.png (if matplotlib available during run)
"""
import argparse
import os
import random
import json
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--env', type=str, default='FrozenLake-v1')
    p.add_argument('--is_slippery', action='store_true', help='Use slippery (stochastic) version (default: False in this script unless --is_slippery passed).')
    p.add_argument('--episodes', type=int, default=10000)
    p.add_argument('--max_steps', type=int, default=100)
    p.add_argument('--alpha', type=float, default=0.1)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--epsilon', type=float, default=1.0)
    p.add_argument('--min_epsilon', type=float, default=0.01)
    p.add_argument('--decay', type=float, default=0.999)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save_dir', type=str, default='results')
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir,'logs'), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir,'plots'), exist_ok=True)

    # We import gymnasium at runtime so that this script can be written without requiring gym in this environment.
    try:
        import gymnasium as gym
    except Exception as e:
        print("gymnasium not available. Install via: pip install gymnasium[all]")
        raise

    random.seed(args.seed)
    np.random.seed(args.seed)

    env = gym.make(args.env, is_slippery=args.is_slippery)
    obs_space = env.observation_space.n
    action_space = env.action_space.n

    Q = np.zeros((obs_space, action_space))
    episode_rewards = []
    successes = []

    epsilon = args.epsilon

    for ep in range(1, args.episodes+1):
        state, _ = env.reset(seed=args.seed+ep)
        total_reward = 0
        done = False
        for step in range(args.max_steps):
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Q-learning update
            best_next = np.max(Q[next_state])
            td_target = reward + args.gamma * best_next
            td_error = td_target - Q[state, action]
            Q[state, action] += args.alpha * td_error

            state = next_state
            total_reward += reward
            if done:
                break

        # logging
        episode_rewards.append(total_reward)
        successes.append(1 if total_reward>0 else 0)

        # epsilon decay
        epsilon = max(args.min_epsilon, epsilon * args.decay)

        # periodic save
        if ep % max(1, args.episodes//10) == 0 or ep==args.episodes:
            np.save(os.path.join(args.save_dir, 'q_table.npy'), Q)
            # save a small summary
            with open(os.path.join(args.save_dir, 'logs', 'training_log.csv'), 'w') as f:
                f.write('episode,reward,success\n')
                for i,(r,s) in enumerate(zip(episode_rewards, successes),1):
                    f.write(f"{i},{r},{s}\n")
            print(f"Episode {ep}/{args.episodes} - avg_reward (last 100): {sum(episode_rewards[-100:])/min(100,len(episode_rewards)):.4f}, epsilon={epsilon:.4f}")

    # final save
    np.save(os.path.join(args.save_dir, 'q_table.npy'), Q)
    with open(os.path.join(args.save_dir, 'seed_and_params.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print('Training finished. Q-table and logs saved in', args.save_dir)

if __name__ == '__main__':
    main()
