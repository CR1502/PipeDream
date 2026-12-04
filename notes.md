# Notes

## Pending Codex reviews

- Step 0 (`collect_data.py`): Codex (`gpt-6.2-astra`) was not available when this step was written. The step's code still needs a Codex review.

## Step 0 deviations from the project prompt

- `FlappyBird-rgb-v0` is not registered by `flappy-bird-gymnasium` 0.4.0. The script uses `FlappyBird-v0` with `render_mode="rgb_array"` and stores `env.render()` frames, because that env's observation is a 180-value LIDAR vector rather than an image.
- A uniform random policy (`env.action_space.sample()`) made every episode exactly 50 frames: the bird flew off the top of the screen around frame 30 and always died at the first pipe, so about 40% of frames had no bird.
- A 10% flap-probability random policy was tried next: average length 50.95, 756 of 1000 episodes still exactly 50 frames, only 47 passed a pipe.
- The policy is now a noisy heuristic, built from the `use_lidar=False` feature observation: flap when the bird is below the next pipe gap's bottom minus `GAP_MARGIN` and not already rising fast. With probability `RANDOM_ACTION_PROBABILITY = 0.1` the action is instead random, flapping with probability `RANDOM_FLAP_PROBABILITY = 0.2`.
- Episodes are capped at `MAX_STEPS = 300` to keep the dataset small enough for step 1 to load every frame into memory as float32 on a 15 GB machine. A capped episode ends without a crash.
