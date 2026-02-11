import io
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from train_output_autoencoder import (
    OutputConvAutoencoder,
    list_shards,
    split_by_shards,
)

import webdataset as wds
from torch.utils.data import DataLoader


# ------------------
# Config
# ------------------
CHECKPOINT_PATH = "/opt/dlami/nvme/data/digital_twin/20260123/checkpoints/best1.pt"
PREPARED_WDS = "/opt/dlami/nvme/data/digital_twin/20260123/prepared_wds"
OUT_PNG = "./outputs/reconstruction_grid_norm01_seeded.png"

N_EXAMPLES = 16           # number of rows
NUM_WORKERS = 0
SHUFFLE = True            # keep shuffle, but make it reproducible
VIZ_SEED = 1234           # <-- change this to get a different (but reproducible) set

INPUT_KEY = "input.npy"    # <-- change if your key is different
OUTPUT_KEY = "output.npy"  # your training target

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------
# Reproducibility helper
# ------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Deterministic behavior (more relevant for training, fine for inference too)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Optional strict determinism (may error if a non-deterministic op is used)
    # torch.use_deterministic_algorithms(True)


# ------------------
# Helper: normalize to [0,1]
# ------------------
def normalize_01(a, vmin=None, vmax=None, eps=1e-8):
    if vmin is None:
        vmin = float(np.min(a))
    if vmax is None:
        vmax = float(np.max(a))
    return (a - vmin) / (vmax - vmin + eps)


# ------------------
# Loader that returns (input, output) with seeded shuffle
# ------------------
def make_input_output_loader(
    shards,
    batch_size: int,
    num_workers: int,
    shuffle_buffer: int,
    normalize: str,
    mean: float,
    std: float,
    input_key: str = "input.npy",
    output_key: str = "output.npy",
    rng=None,  # seeded RNG for reproducible shuffle
):
    ds = wds.WebDataset(shards, resampled=False, shardshuffle=False)

    if shuffle_buffer > 0:
        # rng makes shuffle order deterministic across runs
        ds = ds.shuffle(shuffle_buffer, rng=rng)

    def decode_npy(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            x = np.load(io.BytesIO(x))
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected np.ndarray or bytes, got {type(x)}")
        return x

    def to_float_tensor(arr):
        t = torch.from_numpy(arr)
        if t.dtype != torch.float32:
            t = t.float()
        return t

    def prep_input(x):
        x = decode_npy(x)
        if x.ndim == 2:
            x = x[None, ...]  # (1,H,W)
        return to_float_tensor(x)

    def prep_output(y):
        y = decode_npy(y)
        if y.ndim == 2:
            y = y[None, ...]  # (1,150,218)
        t = to_float_tensor(y)
        if normalize == "standard":
            t = (t - mean) / (std + 1e-8)
        return t

    ds = (
        ds.decode()
          .to_tuple(input_key, output_key)
          .map_tuple(prep_input, prep_output)
    )

    dl_kwargs = dict(
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 2

    loader = DataLoader(
        ds.batched(batch_size, partial=True),
        **dl_kwargs,
    )
    return loader


# ------------------
# Main
# ------------------
def main():
    # Make everything deterministic (Python/NumPy/Torch)
    set_seed(VIZ_SEED)

    # Create a seeded RNG for WebDataset shuffle
    wds_rng = random.Random(VIZ_SEED)

    Path(OUT_PNG).parent.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    model = OutputConvAutoencoder(
        latent_dim=ckpt["args"]["latent_dim"],
        base_ch=ckpt["args"]["base_ch"],
        dropout=ckpt["args"].get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(DEVICE)

    mean = ckpt["mean"]
    std = ckpt["std"]

    print(f"[INFO] loaded checkpoint epoch={ckpt['epoch']}")
    print(f"[INFO] mean={mean:.6f} std={std:.6f}")

    # Recreate validation shards (same logic as training)
    all_shards = list_shards(PREPARED_WDS, pattern="data-*.tar")
    train_frac = ckpt["args"]["train_frac"]
    seed = ckpt["args"]["seed"]
    _, val_shards = split_by_shards(all_shards, seed=seed, train_frac=train_frac)

    print(f"[INFO] total shards: {len(all_shards)} | val shards: {len(val_shards)}")
    print(f"[INFO] viz seed: {VIZ_SEED}")

    # Validation loader that yields (x, y)
    loader = make_input_output_loader(
        val_shards,
        batch_size=1,
        num_workers=NUM_WORKERS,
        shuffle_buffer=2000 if SHUFFLE else 0,
        normalize=ckpt["args"].get("normalize", "standard"),
        mean=mean,
        std=std,
        input_key=INPUT_KEY,
        output_key=OUTPUT_KEY,
        rng=wds_rng,
    )

    # Decide how to visualize input:
    def input_to_image(x_np):
        if x_np.ndim == 3:
            if x_np.shape[0] == 1:
                return x_np[0]
            return x_np.mean(axis=0)
        if x_np.ndim == 2:
            return x_np
        raise ValueError(f"Unexpected input shape for plotting: {x_np.shape}")

    # Collect N examples (store normalized visualizations)
    examples = []
    it = iter(loader)
    for _ in range(N_EXAMPLES):
        try:
            x, y = next(it)
        except StopIteration:
            break

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.no_grad():
            y_hat, _ = model(y)

        # Denormalize targets + recon back to original scale
        y_den = y * std + mean
        yhat_den = y_hat * std + mean

        x_np = x[0].detach().cpu().numpy()
        y_np = y_den[0, 0].detach().cpu().numpy()
        yh_np = yhat_den[0, 0].detach().cpu().numpy()

        # Normalize target & recon to [0,1] using shared range (per-example)
        vmin = float(min(y_np.min(), yh_np.min()))
        vmax = float(max(y_np.max(), yh_np.max()))
        y_norm = normalize_01(y_np, vmin=vmin, vmax=vmax)
        yh_norm = normalize_01(yh_np, vmin=vmin, vmax=vmax)

        # Error in normalized space
        err_norm = yh_norm - y_norm

        examples.append((x_np, y_norm, yh_norm, err_norm))

    if not examples:
        raise RuntimeError("No examples loaded. Check your keys (input.npy/output.npy) and shards.")

    # Compute global error scale for consistent error colorbars
    max_err = max(float(np.max(np.abs(err))) for (_, _, _, err) in examples)
    max_err = max(max_err, 1e-6)

    # Plot grid: rows = examples, cols = 4
    nrows = len(examples)
    ncols = 4
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3.2 * nrows))

    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (x_np, y_norm, yh_norm, err_norm) in enumerate(examples):
        x_img = input_to_image(x_np)

        # Column 0: input (grayscale)
        ax = axes[r, 0]
        im = ax.imshow(x_img, aspect="auto", cmap="gray")
        ax.set_title("Input")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Column 1: target output normalized to [0,1]
        ax = axes[r, 1]
        im = ax.imshow(y_norm, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title("Output (0..1)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Column 2: reconstruction normalized to [0,1]
        ax = axes[r, 2]
        im = ax.imshow(yh_norm, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title("Recon (0..1)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Column 3: error in normalized space (symmetric scale)
        ax = axes[r, 3]
        im = ax.imshow(err_norm, aspect="auto", cmap="bwr", vmin=-max_err, vmax=max_err)
        ax.set_title("Error (norm)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print(f"[DONE] saved seeded normalized grid plot to: {OUT_PNG}")
    print(f"[INFO] rows={nrows}, cols={ncols}, max|err|={max_err:.6f}")


if __name__ == "__main__":
    main()
