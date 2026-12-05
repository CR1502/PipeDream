import csv
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from models.mdn_rnn_model import MDNRNN
from models.vae_model import VAE

VAE_PATH = Path("models/vae.pth")
MDN_RNN_PATH = Path("models/mdn_rnn.pth")
ENCODED_DIR = Path("data/encoded")
OUTPUT_DIR = Path("outputs")
TEMPERATURES = [0.0, 0.1, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 5.0]
SEED_LENGTH = 10
DREAM_STEPS = 300
FLAP_PERIOD = 16
GRID_TIMESTEPS = [0, 50, 100, 150, 200, 250]
RANDOM_SEED = 0
GIF_SCALE = 4
COMBINED_GIF_SCALE = 2
PANEL_GAP = 4
LABEL_HEIGHT = 18
FONT_SIZE = 13
FRAME_DURATION_MS = 40


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models(device):
    vae = VAE()
    vae.load_state_dict(torch.load(VAE_PATH, map_location=device))
    mdn_rnn = MDNRNN()
    mdn_rnn.load_state_dict(torch.load(MDN_RNN_PATH, map_location=device))
    return vae.to(device).eval(), mdn_rnn.to(device).eval()


def episode_length(path):
    with np.load(path) as episode:
        return len(episode["z"])


def load_seed_episode():
    paths = sorted(path for path in ENCODED_DIR.glob("*.npz") if not path.name.startswith("."))
    lengths = [episode_length(path) for path in paths]
    if not lengths or max(lengths) <= SEED_LENGTH:
        raise SystemExit(f"No episode in {ENCODED_DIR} has more than {SEED_LENGTH} frames")
    path = paths[int(np.argmax(lengths))]
    with np.load(path) as episode:
        return path, episode["z"].astype(np.float32), episode["actions"].astype(np.float32)


def dream_action(seed_actions, t):
    index = SEED_LENGTH + t
    if index < len(seed_actions):
        return float(seed_actions[index])
    return 1.0 if t % FLAP_PERIOD == 0 else 0.0


@torch.no_grad()
def dream(mdn_rnn, seed_z, seed_actions, temperature, device):
    torch.manual_seed(RANDOM_SEED)
    prefix_z = torch.from_numpy(seed_z[:SEED_LENGTH]).unsqueeze(0).to(device)
    prefix_actions = torch.from_numpy(seed_actions[:SEED_LENGTH]).unsqueeze(0).to(device)
    _, _, _, hidden = mdn_rnn(prefix_z, prefix_actions)
    z = torch.from_numpy(seed_z[SEED_LENGTH]).view(1, 1, -1).to(device)
    dreamed = []
    for t in range(DREAM_STEPS):
        action = torch.full((1, 1), dream_action(seed_actions, t), device=device)
        log_pi, mu, sigma, hidden = mdn_rnn(z, action, hidden)
        z_next = mdn_rnn.sample(log_pi[:, -1], mu[:, -1], sigma[:, -1], temperature)
        dreamed.append(z_next)
        z = z_next.unsqueeze(1)
    return torch.cat(dreamed)


@torch.no_grad()
def decode(vae, z):
    return vae.decode(z).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


def compute_metrics(frames):
    return float(frames.var(axis=0).mean()), float(np.abs(np.diff(frames, axis=0)).mean())


def labelled_frames(frames, temperature, scale, font):
    height, width = frames.shape[1] * scale, frames.shape[2] * scale
    result = []
    for t, frame in enumerate(frames):
        image = Image.new("RGB", (width, height + LABEL_HEIGHT))
        image.paste(Image.fromarray(frame).resize((width, height), Image.Resampling.NEAREST), (0, LABEL_HEIGHT))
        ImageDraw.Draw(image).text((4, 2), f"tau={temperature}  t={t}", fill="white", font=font)
        result.append(np.asarray(image))
    return np.stack(result)


def combine_panels(panels):
    gap = np.zeros(panels[0].shape[:2] + (PANEL_GAP, 3), dtype=np.uint8)
    parts = []
    for panel in panels:
        parts.extend([panel, gap])
    return np.concatenate(parts[:-1], axis=2)


def save_comparison_grid(dreams, path):
    fig = Figure(figsize=(1.6 * len(GRID_TIMESTEPS), 1.6 * len(TEMPERATURES)), layout="constrained")
    axes = fig.subplots(len(TEMPERATURES), len(GRID_TIMESTEPS), squeeze=False)
    for row, (temperature, frames) in enumerate(zip(TEMPERATURES, dreams)):
        for col, t in enumerate(GRID_TIMESTEPS):
            ax = axes[row, col]
            ax.imshow(frames[t], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"t = {t}")
            if col == 0:
                ax.set_ylabel(rf"$\tau$ = {temperature}", fontsize=11)
    fig.suptitle("Dreamed frames by temperature")
    fig.savefig(path, dpi=150, bbox_inches="tight")


def save_metrics(metrics, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["temperature", "mean_pixel_variance", "mean_consecutive_abs_diff"])
        writer.writerows(metrics)
    print(f"{'temperature':>11}  {'mean_pixel_variance':>19}  {'mean_consecutive_abs_diff':>25}")
    for temperature, variance, diff in metrics:
        print(f"{temperature:>11}  {variance:>19.4e}  {diff:>25.4e}")


def main():
    device = get_device()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vae, mdn_rnn = load_models(device)
    seed_path, seed_z, seed_actions = load_seed_episode()
    print(f"Device: {device}")
    real_steps = min(len(seed_actions) - SEED_LENGTH, DREAM_STEPS)
    print(f"Seed episode: {seed_path} ({len(seed_z)} frames, real actions for {real_steps} of {DREAM_STEPS} dream steps)")
    font = ImageFont.load_default(size=FONT_SIZE)
    dreams = []
    metrics = []
    for temperature in TEMPERATURES:
        frames = decode(vae, dream(mdn_rnn, seed_z, seed_actions, temperature, device))
        metrics.append((temperature,) + compute_metrics(frames))
        frames = (frames * 255).round().astype(np.uint8)
        dreams.append(frames)
        gif_path = OUTPUT_DIR / f"dream_tau_{temperature}.gif"
        iio.imwrite(gif_path, labelled_frames(frames, temperature, GIF_SCALE, font), duration=FRAME_DURATION_MS, loop=0)
        print(f"Saved {gif_path}")
    save_comparison_grid(dreams, OUTPUT_DIR / "temperature_comparison.png")
    print(f"Saved {OUTPUT_DIR / 'temperature_comparison.png'}")
    panels = [labelled_frames(frames, t, COMBINED_GIF_SCALE, font) for t, frames in zip(TEMPERATURES, dreams)]
    iio.imwrite(OUTPUT_DIR / "dream_all_temperatures.gif", combine_panels(panels), duration=FRAME_DURATION_MS, loop=0)
    print(f"Saved {OUTPUT_DIR / 'dream_all_temperatures.gif'}")
    save_metrics(metrics, OUTPUT_DIR / "temperature_metrics.csv")
    print(f"Saved {OUTPUT_DIR / 'temperature_metrics.csv'}")


if __name__ == "__main__":
    main()
