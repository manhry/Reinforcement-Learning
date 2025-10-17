"""Render a few episodes from a Q-table and optionally save frames as images.
Usage:
  python render_episode.py --qtable results/q_table.npy --episodes 5 --out_dir results/frames
"""
import argparse, os, numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--qtable', type=str, default='results/q_table.npy')
    p.add_argument('--env', type=str, default='FrozenLake-v1')
    p.add_argument('--is_slippery', action='store_true')
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--out_dir', type=str, default='results/frames')
    p.add_argument('--seed', type=int, default=999)
    return p.parse_args()

def main():
    args = parse_args()
    try:
        import gymnasium as gym
    except Exception as e:
        print('gymnasium not available. Install via: pip install gymnasium[all]')
        raise

    Q = np.load(args.qtable)
    os.makedirs(args.out_dir, exist_ok=True)
    env = gym.make(args.env, render_mode='rgb_array', is_slippery=args.is_slippery)

    for ep in range(args.episodes):
        state, _ = env.reset(seed=args.seed+ep)
        frames = []
        done = False
        frames.append(env.render())
        for step in range(200):
            action = int(np.argmax(Q[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            frames.append(env.render())
            if terminated or truncated:
                break
        # save frames as numpy arrays
        np.save(os.path.join(args.out_dir, f'episode_{ep}_frames.npy'), np.array(frames, dtype=object))
        print(f"Saved frames for episode {ep} (len={len(frames)}) to {args.out_dir}")

if __name__ == '__main__':
    main()
