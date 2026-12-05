import glob
import math
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from models.mdn_rnn_model import MDNRNN

DATA_DIR = "data/encoded"
MODEL_PATH = "models/mdn_rnn.pth"
CHECKPOINT_PATH = "models/mdn_rnn_checkpoint.pth"
PLOT_PATH = "outputs/mdn_rnn_loss.png"
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 1.0
EPOCHS = 100
CHECKPOINT_EVERY = 5
LOG_2PI = math.log(2 * math.pi)


class LatentSequenceDataset(Dataset):
    def __init__(self, data_dir):
        self.episodes = []
        for path in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
            with np.load(path) as data:
                z = torch.from_numpy(data["z"].astype(np.float32))
                actions = torch.from_numpy(data["actions"].astype(np.float32))
            if len(z) >= 2:
                self.episodes.append((z, actions))

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        z, actions = self.episodes[index]
        return z[:-1], actions[:-1], z[1:]


def collate_fn(batch):
    z_in, actions_in, z_next = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in z_in])
    mask = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
    return (
        pad_sequence(z_in, batch_first=True),
        pad_sequence(actions_in, batch_first=True),
        pad_sequence(z_next, batch_first=True),
        mask,
    )


def mdn_nll(log_pi, mu, sigma, target):
    target = target.unsqueeze(-2)
    log_prob = -0.5 * ((target - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * LOG_2PI
    return -torch.logsumexp(log_pi + log_prob.sum(-1), dim=-1)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_loss_plot(loss_history):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("NLL loss per timestep")
    plt.title("MDN-RNN training loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()


def main():
    device = get_device()
    print(f"Using device: {device}")

    dataset = LatentSequenceDataset(DATA_DIR)
    if len(dataset) == 0:
        raise SystemExit(f"No encoded episodes with at least 2 timesteps found in {DATA_DIR}")
    print(f"Loaded {len(dataset)} episodes")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    model = MDNRNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    start_epoch = 0
    loss_history = []

    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        loss_history = list(checkpoint.get("loss_history", []))
        print(f"Resuming from epoch {start_epoch}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

    for epoch in range(start_epoch + 1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_steps = 0
        for z_in, actions_in, z_next, mask in loader:
            z_in = z_in.to(device)
            actions_in = actions_in.to(device)
            z_next = z_next.to(device)
            mask = mask.to(device)

            log_pi, mu, sigma, _ = model(z_in, actions_in)
            nll = mdn_nll(log_pi, mu, sigma, z_next)[mask]
            loss = nll.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_loss += loss.item() * nll.numel()
            total_steps += nll.numel()

        epoch_loss = total_loss / total_steps
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {epoch_loss:.4f}")

        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": epoch_loss,
                    "loss_history": loss_history,
                },
                CHECKPOINT_PATH + ".tmp",
            )
            os.replace(CHECKPOINT_PATH + ".tmp", CHECKPOINT_PATH)
            print(f"Saved checkpoint at epoch {epoch}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    save_loss_plot(loss_history)
    print(f"Saved loss plot to {PLOT_PATH}")


if __name__ == "__main__":
    main()
