import glob
import os

import numpy as np
import torch

from models.vae_model import LATENT_DIM, VAE

EPISODES_DIR = "data/episodes"
ENCODED_DIR = "data/encoded"
MODEL_PATH = "models/vae.pth"
BATCH_SIZE = 256
PRINT_EVERY = 100


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_vae(device):
    model = VAE()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.to(device)
    model.eval()
    return model


def encode_frames(model, frames, device):
    z = np.empty((len(frames), LATENT_DIM), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(frames), BATCH_SIZE):
            batch = torch.from_numpy(frames[start:start + BATCH_SIZE])
            batch = batch.permute(0, 3, 1, 2).contiguous().float().to(device)
            mu, logvar = model.encode(batch)
            z[start:start + BATCH_SIZE] = model.reparameterize(mu, logvar).cpu().numpy()
    return z


def main():
    paths = sorted(glob.glob(os.path.join(EPISODES_DIR, "*.npz")))
    if not paths:
        raise SystemExit(f"No episode files found in {EPISODES_DIR}")

    device = get_device()
    print(f"Using device: {device}")
    model = load_vae(device)
    os.makedirs(ENCODED_DIR, exist_ok=True)

    total_latents = 0
    for i, path in enumerate(paths, 1):
        with np.load(path) as episode:
            frames = episode["frames"]
            actions = episode["actions"]
            rewards = episode["rewards"]

        z = encode_frames(model, frames, device)
        np.savez(os.path.join(ENCODED_DIR, os.path.basename(path)), z=z, actions=actions, rewards=rewards)
        total_latents += len(z)

        if i % PRINT_EVERY == 0 or i == len(paths):
            print(f"Processed {i}/{len(paths)} episodes, {total_latents} latent vectors generated")

    print(f"Done. Saved {len(paths)} encoded episodes ({total_latents} latent vectors) to {ENCODED_DIR}")


if __name__ == "__main__":
    main()
