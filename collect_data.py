import os

import flappy_bird_gymnasium
import gymnasium
import numpy as np
from PIL import Image

ENV_ID = "FlappyBird-v0"
NUM_EPISODES = 1000
FRAME_SIZE = 64
OUTPUT_DIR = os.path.join("data", "episodes")
PROGRESS_INTERVAL = 100
SEED = 0
MAX_STEPS = 300
RANDOM_ACTION_PROBABILITY = 0.1
RANDOM_FLAP_PROBABILITY = 0.2
PIPE_PASSED_THRESHOLD = 0.02
GAP_MARGIN = 0.08
MIN_FLAP_VELOCITY = -0.2
PIPE_X_INDICES = (0, 3, 6)
PLAYER_Y_INDEX = 9
PLAYER_VELOCITY_INDEX = 10


def preprocess_frame(rgb_frame):
    frame = np.asarray(rgb_frame)[:, :, :3].astype(np.uint8)
    resized = Image.fromarray(frame).resize((FRAME_SIZE, FRAME_SIZE), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def heuristic_action(observation):
    gap_bottom = observation[PIPE_X_INDICES[-1] + 2]
    for pipe_x_index in PIPE_X_INDICES:
        if observation[pipe_x_index] > PIPE_PASSED_THRESHOLD:
            gap_bottom = observation[pipe_x_index + 2]
            break
    below_gap = observation[PLAYER_Y_INDEX] > gap_bottom - GAP_MARGIN
    not_rising_fast = observation[PLAYER_VELOCITY_INDEX] > MIN_FLAP_VELOCITY
    return int(below_gap and not_rising_fast)


def choose_action(observation, rng):
    if rng.random() < RANDOM_ACTION_PROBABILITY:
        return int(rng.random() < RANDOM_FLAP_PROBABILITY)
    return heuristic_action(observation)


def run_episode(env, rng, seed):
    observation, _ = env.reset(seed=seed)
    frames = []
    actions = []
    rewards = []
    done = False
    while not done:
        action = choose_action(observation, rng)
        frames.append(preprocess_frame(env.render()))
        observation, reward, terminated, truncated, _ = env.step(action)
        actions.append(int(action))
        rewards.append(float(reward))
        done = terminated or truncated or len(actions) >= MAX_STEPS
    return {
        "frames": np.stack(frames).astype(np.float32),
        "actions": np.array(actions, dtype=np.int64),
        "rewards": np.array(rewards, dtype=np.float32),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    env = gymnasium.make(ENV_ID, render_mode="rgb_array", use_lidar=False)
    rng = np.random.default_rng(SEED)
    lengths = []
    for episode_index in range(NUM_EPISODES):
        episode = run_episode(env, rng, SEED + episode_index)
        path = os.path.join(OUTPUT_DIR, f"episode_{episode_index:04d}.npz")
        np.savez_compressed(path, **episode)
        lengths.append(len(episode["actions"]))
        if (episode_index + 1) % PROGRESS_INTERVAL == 0:
            print(f"Collected {episode_index + 1}/{NUM_EPISODES} episodes, {sum(lengths)} frames so far")
    env.close()
    lengths = np.array(lengths)
    print("Summary")
    print(f"Total frames collected: {int(lengths.sum())}")
    print(f"Average episode length: {lengths.mean():.2f}")
    print(f"Min episode length: {int(lengths.min())}")
    print(f"Max episode length: {int(lengths.max())}")


if __name__ == "__main__":
    main()
