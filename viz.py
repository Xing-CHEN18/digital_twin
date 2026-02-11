import io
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
OUT_PNG = "./outputs/reconstruction_grid.png"

N_EXAMPLES = 16          # number of rows
NUM_WORKERS = 0
SHUFFLE = True          # show different examples each run

INPUT_KEY = "input.npy"   # <-- change if your key is different
OUTPUT_KEY = "output.npy" # your training target

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------
# Loader that returns (input, output)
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
):
    ds = wds.WebDataset(shards, resampled=False, shardshuffle=False)

    if shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)

    def decode_npy(x):
        # x may be bytes or ndarray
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
        # Make it (C,H,W) for visualization if needed
        if x.ndim == 2:
            x = x[None, ...]
        return to_float_tensor(x)

    def prep_output(y):
        y = decode_npy(y)
        # Ensure (1,150,218)
        if y.ndim == 2:
            y = y[None, ...]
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
    )

    # Collect N examples
    examples = []
    it = iter(loader)
    for i in range(N_EXAMPLES):
        try:
            x, y = next(it)  # each is (1, C, H, W) for x, and (1,1,150,218) for y
        except StopIteration:
            break

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.no_grad():
            y_hat, z = model(y)

        # Denormalize targets + recon
        y_den = y * std + mean
        yhat_den = y_hat * std + mean

        # Prepare for plotting (remove batch dim)
        x_np = x[0].detach().cpu().numpy()           # (C,H,W) or (1,H,W)
        y_np = y_den[0, 0].detach().cpu().numpy()    # (150,218)
        yh_np = yhat_den[0, 0].detach().cpu().numpy()
        err_np = yh_np - y_np

        examples.append((x_np, y_np, yh_np, err_np))

    if not examples:
        raise RuntimeError("No examples loaded. Check your keys (input.npy/output.npy) and shards.")

    # Decide how to visualize input:
    # - If input has multiple channels, show channel 0 only (or mean over channels).
    def input_to_image(x_np):
        if x_np.ndim == 3:
            # (C,H,W)
            if x_np.shape[0] == 1:
                return x_np[0]
            else:
                # show average across channels to get a single heatmap
                return x_np.mean(axis=0)
        elif x_np.ndim == 2:
            return x_np
        else:
            raise ValueError(f"Unexpected input shape for plotting: {x_np.shape}")

    # Plot grid: rows = examples, cols = 4
    nrows = len(examples)
    ncols = 4
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3.2 * nrows))

    # If only one row, axes is 1D; normalize to 2D indexing
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (x_np, y_np, yh_np, err_np) in enumerate(examples):
        x_img = input_to_image(x_np)

        # Column 0: input (grayscale)
        ax = axes[r, 0]
        im = ax.imshow(
            x_img,
            aspect="auto",
            cmap="gray"
        )
        ax.set_title("Input")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


        # Column 1: target output
        ax = axes[r, 1]
        im = ax.imshow(y_np, aspect="auto")
        ax.set_title("Target output")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Column 2: reconstruction
        ax = axes[r, 2]
        im = ax.imshow(yh_np, aspect="auto")
        ax.set_title("Reconstruction")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Column 3: error
        ax = axes[r, 3]
        im = ax.imshow(err_np, aspect="auto", cmap="bwr")
        ax.set_title("Error (recon - target)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close(fig)

    print(f"[DONE] saved grid plot to: {OUT_PNG}")
    print(f"[INFO] rows={nrows}, cols={ncols}")


if __name__ == "__main__":
    main()
