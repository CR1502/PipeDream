import os

import flappy_bird_gymnasium
import gymnasium
import numpy as np
from PIL import Image

ENV_ID = "FlappyBird-v0"
NUM_EPISODES = 250
FRAME_SIZE = 64
OUTPUT_DIR = os.path.join("data", "episodes")
PROGRESS_INTERVAL = 100
SEED = 0
MAX_STEPS = 500
RANDOM_EPISODE_FRACTION = 0.2
RANDOM_ACTION_PROBABILITY = 0.2
RANDOM_FLAP_PROBABILITY = 0.5
FLAP_RISE = 0.09
SAFETY_MARGIN = 0.03
PIPE_PASSED_THRESHOLD = 0.02
GAP_MARGIN = 0.08
MIN_FLAP_VELOCITY = -0.2
PIPE_X_INDICES = (0, 3, 6)
PLAYER_Y_INDEX = 9
PLAYER_VELOCITY_INDEX = 10
GAP_TOP_OFFSET = 1
GAP_BOTTOM_OFFSET = 2


def preprocess_frame(rgb_frame):
    frame = np.asarray(rgb_frame)[:, :, :3].astype(np.uint8)
    resized = Image.fromarray(frame).resize((FRAME_SIZE, FRAME_SIZE), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def next_gap(observation):
    pipe_x_index = PIPE_X_INDICES[-1]
    for candidate in PIPE_X_INDICES:
        if observation[candidate] > PIPE_PASSED_THRESHOLD:
            pipe_x_index = candidate
            break
    return observation[pipe_x_index + GAP_TOP_OFFSET], observation[pipe_x_index + GAP_BOTTOM_OFFSET]


def heuristic_action(observation):
    _, gap_bottom = next_gap(observation)
    below_gap = observation[PLAYER_Y_INDEX] > gap_bottom - GAP_MARGIN
    not_rising_fast = observation[PLAYER_VELOCITY_INDEX] > MIN_FLAP_VELOCITY
    return int(below_gap and not_rising_fast)


def is_safe(observation, action, planned_action):
    gap_top, gap_bottom = next_gap(observation)
    player_y = observation[PLAYER_Y_INDEX]
    if action == 1:
        rising = observation[PLAYER_VELOCITY_INDEX] < 0
        return not rising and player_y - FLAP_RISE >= gap_top + SAFETY_MARGIN
    if planned_action == 1:
        return player_y <= gap_bottom - GAP_MARGIN + SAFETY_MARGIN / 2
    return True


def choose_action(env, observation, rng, random_policy):
    if random_policy:
        return int(env.action_space.sample())
    planned_action = heuristic_action(observation)
    if rng.random() >= RANDOM_ACTION_PROBABILITY:
        return planned_action
    action = int(rng.random() < RANDOM_FLAP_PROBABILITY)
    if is_safe(observation, action, planned_action):
        return action
    return planned_action


def run_episode(env, rng, seed, random_policy):
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    frames = []
    actions = []
    rewards = []
    done = False
    while not done:
        action = choose_action(env, observation, rng, random_policy)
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
    num_random_episodes = int(round(NUM_EPISODES * RANDOM_EPISODE_FRACTION))
    random_episodes = set(rng.choice(NUM_EPISODES, size=num_random_episodes, replace=False).tolist())
    for episode_index in range(NUM_EPISODES):
        episode = run_episode(env, rng, SEED + episode_index, episode_index in random_episodes)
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
