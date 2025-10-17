"""
make_gif.py
Generate a GIF demo of the trained Q-learning agent on FrozenLake-v1.

Usage:
    python make_gif.py

Output:
    results/agent_play.gif
"""

import os
import numpy as np
import imageio.v2 as imageio

FRAMES_PATH = "results/frames/episode_0_frames.npy"
OUTPUT_PATH = "results/agent_play.gif"

def main():
    if not os.path.exists(FRAMES_PATH):
        print(f"[ERROR] File not found: {FRAMES_PATH}")
        print("Please run: python render_episode.py --qtable results/q_table.npy --episodes 1 --out_dir results/frames")
        return

    print(f"[INFO] Loading frames from {FRAMES_PATH}")
    frames = np.load(FRAMES_PATH, allow_pickle=True)

    clean_frames = []
    for f in frames:
        arr = np.array(f)
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1 else arr.astype(np.uint8)
        if arr.ndim == 4:
            arr = arr[0]
        clean_frames.append(arr)

    print(f"[INFO] Processed {len(clean_frames)} frames successfully.")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    imageio.mimsave(OUTPUT_PATH, clean_frames, fps=2)

    print(f"[DONE] GIF saved at: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
