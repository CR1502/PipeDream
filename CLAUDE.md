# PipeDream: World Model for Flappy Bird

## Workflow rules

- Implement only ONE step at a time. Do not write code for a later step until the current step is finished, reviewed and approved by the user.
- Coder / reviewer system:
  - Coder: Claude Opus 5.5 (`claude-opus-5-5`) writes the code for the current step.
  - Reviewer: Codex with model `gpt-6.2-astra` reviews the coder's work (read-only), and the coder fixes valid findings.
  - If Codex (or the `gpt-6.2-astra` model) is not available, add an entry to `notes.md` saying that the step's code still needs a Codex review.
- Code style for every script: no inline comments anywhere in the code.

## Step status

| Step | Script | Status |
|------|--------|--------|
| 0 | collect_data.py | In progress |
| 1 | train_vae.py, models/vae_model.py | Not started |
| 2 | encode_dataset.py | Not started |
| 3 | train_mdn_rnn.py, models/mdn_rnn_model.py | Not started |
| 4 | dream_sweep.py | Not started |

## Project prompt

Step 0: Data Collection
Write a Python script called collect_data.py that collects gameplay
frame sequences from the Flappy Bird environment for training a
World Model.

Dependencies: flappy-bird-gymnasium, gymnasium, numpy, PIL or cv2.

Requirements:

1. Create the environment with gymnasium.make("FlappyBird-rgb-v0").

2. Run 1000 episodes using a random policy
   (env.action_space.sample()).

3. For each episode, store the sequence of:
   - Observations (RGB frames), resized from 288x512 to 64x64
   - Actions taken (0 or 1)
   - Rewards received

4. Each episode should be saved as a dictionary:
   {"frames": np.array shape (T, 64, 64, 3),
    "actions": np.array shape (T,),
    "rewards": np.array shape (T,)}
   where T is the episode length.

5. Normalize pixel values to float32 in [0, 1] by dividing by 255.

6. Save each episode as a separate .npz file in data/episodes/.
   Filename format: episode_0000.npz, episode_0001.npz, etc.

7. Print progress every 100 episodes.

8. After all episodes, print summary: total frames collected,
   average/min/max episode length.

Note: Random policy episodes will be short (bird dies quickly).
This is expected and fine. Do NOT use render_mode="human".

Code style: Do not use inline comments anywhere in the code.

Step 1: Train the VAE
Write a PyTorch training script called train_vae.py that trains a
convolutional Variational Autoencoder (VAE) on the collected
Flappy Bird frames.

Dependencies: torch, torchvision, numpy, matplotlib.

Background: The VAE compresses 64x64 RGB frames into a small
latent vector z. The encoder maps an image to a mean and
log-variance, we sample z using the reparameterization trick,
and the decoder reconstructs the image from z. The loss is
reconstruction (MSE or BCE) + KL divergence.

Architecture:
- Encoder: 4 conv layers (32, 64, 128, 256 channels),
  stride 2, kernel 4, ReLU activations. Flatten and project
  to mu and logvar vectors of size LATENT_DIM = 32.
- Reparameterization: z = mu + std * epsilon,
  epsilon ~ N(0,1)
- Decoder: Mirror of encoder. Project z to flat vector,
  reshape, 4 transposed conv layers back to 64x64x3.
  Sigmoid on final output.

Data loading:
- Load all .npz files from data/episodes/.
- Extract all frames into one flat dataset of
  (N, 3, 64, 64) tensors (channels first for PyTorch).
- Use DataLoader with batch_size=64, shuffle=True.

Training:
- Adam optimizer, lr=1e-3.
- Loss = MSE reconstruction + KL divergence
  (weight the KL term by a factor of 1.0 to start).
- Train for 20 epochs.
- Print loss every epoch.
- Save model weights to models/vae.pth after training.
- Save a grid of 8 original vs reconstructed images
  to outputs/vae_reconstructions.png after training
  to visually verify quality.

Checkpointing:
- Save a checkpoint every 5 epochs to models/vae_checkpoint.pth
  containing: model state_dict, optimizer state_dict,
  current epoch number, and current loss.
- On startup, check if models/vae_checkpoint.pth exists.
  If it does, load it and resume training from that epoch.
- Print a message when resuming: "Resuming from epoch X".

The model class should be in a separate file called
models/vae_model.py so it can be imported by later scripts.

Code style: Do not use inline comments anywhere in the code.

Step 2: Encode the Dataset
Write a Python script called encode_dataset.py that runs all
collected episode frames through the trained VAE encoder to
produce sequences of latent vectors for MDN-RNN training.

Dependencies: torch, numpy.

This script:

1. Load the trained VAE from models/vae.pth
   (import the model class from models/vae_model.py).

2. For each .npz episode file in data/episodes/:
   a. Load the frames (T, 64, 64, 3).
   b. Convert to torch tensor, channels-first (T, 3, 64, 64).
   c. Pass through the VAE encoder to get mu and logvar.
   d. Sample z using the reparameterization trick.
      Result: (T, LATENT_DIM) array of latent vectors.
   e. Save a new .npz file to data/encoded/ containing:
      - "z": np.array shape (T, 32) — the latent vectors
      - "actions": np.array shape (T,) — copied from the
        original episode
      - "rewards": np.array shape (T,) — copied from the
        original episode

3. Process in batches of 256 frames at a time per episode
   to avoid GPU memory issues. Use torch.no_grad().

4. Use the same filename convention:
   data/encoded/episode_0000.npz, etc.

5. Print progress: episodes processed, total latent vectors
   generated.

The output of this script is the training data for the MDN-RNN.

Code style: Do not use inline comments anywhere in the code.

Step 3: Train the MDN-RNN
Write a PyTorch training script called train_mdn_rnn.py that trains
a Mixture Density Network RNN on the encoded latent sequences.

Dependencies: torch, numpy, matplotlib.

Background: The MDN-RNN predicts the next latent vector z_{t+1}
given the current z_t and action a_t. It uses an LSTM whose
output parameterizes a Gaussian Mixture Model (GMM) over the
next z. At dream time, we sample from this GMM — and the
temperature parameter tau scales how widely we sample.

Architecture (put the model class in models/mdn_rnn_model.py):

- Input: concatenation of z_t (dim 32) and a_t (dim 1) = 33.
- LSTM: hidden_size=256, 1 layer.
- MDN output head: for each of the 32 latent dimensions,
  predict a mixture of NUM_GAUSSIANS=5 components.
  That means the output layer produces, per timestep:
  - pi: (NUM_GAUSSIANS,) mixture weights (apply softmax)
  - mu: (NUM_GAUSSIANS, LATENT_DIM) means
  - sigma: (NUM_GAUSSIANS, LATENT_DIM) std devs
    (apply exp to keep positive)
  Total output size = NUM_GAUSSIANS * (1 + 2 * LATENT_DIM)
  = 5 * (1 + 64) = 325.

Loss: Negative log-likelihood of z_{t+1} under the predicted
mixture distribution.

Data loading:
- Load encoded episodes from data/encoded/.
- Each episode is a variable-length sequence.
- Use a custom Dataset and collate_fn that pads sequences
  to the max length in the batch, with a mask.
- batch_size=32, shuffle=True.
- Input at time t: (z_t, a_t). Target: z_{t+1}.
  So each sequence of length T yields T-1 training pairs.

Training:
- Adam optimizer, lr=1e-3.
- Gradient clipping at max_norm=1.0.
- Train for 30 epochs.
- Print average loss per epoch.
- Save model weights to models/mdn_rnn.pth.
- Save a loss curve plot to outputs/mdn_rnn_loss.png.

Checkpointing:
- Save a checkpoint every 5 epochs to
  models/mdn_rnn_checkpoint.pth containing: model state_dict,
  optimizer state_dict, current epoch number, and current loss.
- On startup, check if models/mdn_rnn_checkpoint.pth exists.
  If it does, load it and resume training from that epoch.
- Print a message when resuming: "Resuming from epoch X".

Critical: implement a sample(pi, mu, sigma, temperature)
method on the model that:
1. Divides the logits of pi by temperature before softmax
   (adjusts which component is selected).
2. Multiplies sigma by sqrt(temperature)
   (adjusts spread of sampling).
3. Selects a component from the adjusted pi.
4. Samples from N(mu_selected, sigma_adjusted).
This is the function we will sweep over in the next step.

Code style: Do not use inline comments anywhere in the code.

Step 4: Temperature Sweep and Dream Generation
Write a Python script called dream_sweep.py that generates
"dream" rollouts from the trained World Model at different
temperature values and saves them as side-by-side comparison
videos and image grids.

Dependencies: torch, numpy, PIL, matplotlib, imageio (for
saving gifs/mp4s).

This is the payoff script — it produces the visual results
for the project.

Procedure:

1. Load the trained VAE (models/vae.pth) and MDN-RNN
   (models/mdn_rnn.pth).

2. Load one real episode from data/encoded/ as the seed.
   Take the first 10 frames as the "real" prefix to
   initialize the LSTM hidden state.

3. For each temperature in [0.1, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
   a. Reset the LSTM hidden state.
   b. Feed the 10-frame seed sequence through the MDN-RNN
      to warm up the hidden state.
   c. Starting from z_10, autoregressively dream for
      300 timesteps:
      - Use a fixed action policy during dreaming
        (alternate flap/no-flap every 8 steps, or
        use the actions from a real episode if available).
      - At each step: predict the mixture parameters,
        sample z_{t+1} using the temperature-scaled
        sample() method, feed it back as input.
      - Store each sampled z.
   d. Decode all dreamed z vectors back to 64x64 images
      using the VAE decoder.
   e. Save the dreamed frames as a gif:
      outputs/dream_tau_0.1.gif, outputs/dream_tau_1.0.gif, etc.

4. Create a comparison image grid (outputs/temperature_comparison.png):
   - Rows = different temperature values.
   - Columns = frames at timesteps 0, 50, 100, 150, 200, 250.
   - Label each row with its tau value.
   This single image is the key visual result of the project.

5. Create a combined gif (outputs/dream_all_temperatures.gif)
   that shows all temperatures side by side, playing
   simultaneously.

6. For each temperature, compute and print:
   - Mean pixel variance across dreamed frames
     (higher = more chaotic).
   - Mean absolute difference between consecutive frames
     (higher = less temporal coherence).
   Save these metrics to outputs/temperature_metrics.csv.

The outputs/ directory should contain everything needed
for a presentation: individual gifs per temperature,
the comparison grid, the combined gif, and the metrics CSV.

Code style: Do not use inline comments anywhere in the code.
