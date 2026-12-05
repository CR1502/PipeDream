import glob
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.vae_model import LATENT_DIM, VAE, vae_loss

DATA_DIR = os.path.join("data", "episodes")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(MODEL_DIR, "vae.pth")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "vae_checkpoint.pth")
RECONSTRUCTION_PATH = os.path.join(OUTPUT_DIR, "vae_reconstructions.png")
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
KL_WEIGHT = 0.5
NUM_EPOCHS = 50
CHECKPOINT_INTERVAL = 5
NUM_RECONSTRUCTIONS = 8
SEED = 0


def load_frames(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")
    episodes = []
    for path in paths:
        with np.load(path) as episode:
            frames = np.round(episode["frames"] * 255.0).astype(np.uint8)
        episodes.append(frames.transpose(0, 3, 1, 2))
    frames = torch.from_numpy(np.concatenate(episodes, axis=0))
    print(f"Loaded {frames.shape[0]} frames from {len(paths)} episodes, tensor shape {tuple(frames.shape)}")
    return frames


def to_float(batch, device):
    return batch.to(device, non_blocking=True).float().div_(255.0)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_reconstruction = 0.0
    total_kl = 0.0
    total_samples = 0
    for (batch,) in loader:
        images = to_float(batch, device)
        reconstruction, mu, logvar = model(images)
        loss, reconstruction_loss, kl_loss = vae_loss(reconstruction, images, mu, logvar, KL_WEIGHT)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_reconstruction += reconstruction_loss.item() * batch_size
        total_kl += kl_loss.item() * batch_size
        total_samples += batch_size
    return total_loss / total_samples, total_reconstruction / total_samples, total_kl / total_samples


def save_checkpoint(model, optimizer, epoch, loss):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "loss": loss,
        },
        CHECKPOINT_PATH + ".tmp",
    )
    os.replace(CHECKPOINT_PATH + ".tmp", CHECKPOINT_PATH)


def load_checkpoint(model, optimizer, device):
    if not os.path.exists(CHECKPOINT_PATH):
        return 0
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    print(f"Resuming from epoch {start_epoch}")
    return start_epoch


def save_reconstructions(model, frames, device):
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(frames.shape[0], generator=generator)[:NUM_RECONSTRUCTIONS]
    model.eval()
    with torch.no_grad():
        originals = to_float(frames[indices], device)
        mu, _ = model.encode(originals)
        reconstructions = model.decode(mu)
    originals = originals.cpu().permute(0, 2, 3, 1).numpy()
    reconstructions = reconstructions.cpu().permute(0, 2, 3, 1).numpy()
    figure, axes = plt.subplots(2, NUM_RECONSTRUCTIONS, figsize=(2 * NUM_RECONSTRUCTIONS, 4.5))
    for column in range(NUM_RECONSTRUCTIONS):
        axes[0, column].imshow(originals[column])
        axes[1, column].imshow(reconstructions[column])
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    axes[0, 0].set_title("Original", loc="left")
    axes[1, 0].set_title("Reconstructed", loc="left")
    figure.tight_layout()
    figure.savefig(RECONSTRUCTION_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved reconstructions to {RECONSTRUCTION_PATH}")


def main():
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    frames = load_frames(DATA_DIR)
    loader = DataLoader(
        TensorDataset(frames),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    model = VAE(LATENT_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start_epoch = load_checkpoint(model, optimizer, device)

    for epoch in range(start_epoch, NUM_EPOCHS):
        loss, reconstruction_loss, kl_loss = train_one_epoch(model, loader, optimizer, device)
        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - loss: {loss:.4f} "
            f"(reconstruction: {reconstruction_loss:.4f}, kl: {kl_loss:.4f})"
        )
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(model, optimizer, epoch + 1, loss)
            print(f"Saved checkpoint at epoch {epoch + 1} to {CHECKPOINT_PATH}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved model weights to {MODEL_PATH}")
    save_reconstructions(model, frames, device)


if __name__ == "__main__":
    main()
