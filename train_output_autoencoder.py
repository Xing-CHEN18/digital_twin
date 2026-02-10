#!/usr/bin/env python3
import argparse
import gzip
import io
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import webdataset as wds


# ----------------------------
# Utils: shard listing + random split
# ----------------------------
from pathlib import Path
from typing import Iterable

def list_shards(
    prepared_root: str,
    pattern: str = "data-*.tar",
    exclude_dirs: Iterable[str] = (),
):
    """
    List shard files under prepared_root, excluding shards that live
    inside directories whose name is in exclude_dirs.

    Example:
        exclude_dirs = {"twinData0000", "twinData0001"}
    """
    root = Path(prepared_root)
    exclude_dirs = {"twinData0000", "twinData0001", "twinData0002"}
    exclude_dirs = set(exclude_dirs)

    shards = []
    for p in root.rglob(pattern):
        # p.parent.name is the folder containing data-xxxxx.tar
        if p.parent.name in exclude_dirs:
            continue
        shards.append(str(p))

    shards = sorted(shards)

    if not shards:
        raise RuntimeError(
            f"No shards found under {prepared_root} with pattern {pattern} "
            f"after excluding dirs={exclude_dirs}"
        )

    return shards



def split_by_shards(shards, seed=123, train_frac=0.9):
    """
    Random split at the shard level.
    """
    rng = random.Random(seed)
    shards = list(shards)
    rng.shuffle(shards)
    n = len(shards)
    n_train = max(1, int(n * train_frac))
    train_shards = shards[:n_train]
    val_shards = shards[n_train:]
    if not val_shards:
        if len(train_shards) > 1:
            val_shards = [train_shards.pop()]
        else:
            val_shards = train_shards
    return train_shards, val_shards


# ----------------------------
# Dataset / Loader
# ----------------------------
def make_output_only_loader(
    shards,
    batch_size: int,
    num_workers: int,
    training: bool,
    shuffle_buffer: int,
    normalize: str = "none",   # "none" | "standard"
    mean: float = 0.0,
    std: float = 1.0,
    resampled: bool = False,
    samples_per_epoch: int | None = None,
    output_key: str = "output.npy.gz",
):
    """
    Loads output.npy from WebDataset shards.

    Expected per-sample:
      - output.npy : (150,218) or (1,150,218)

    Returns batches as:
      - y: (B,1,150,218) float32
    """
    ds = wds.WebDataset(shards, resampled=(training and resampled))

    if training and shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)

    # If resampled=True, dataset can be infinite. with_epoch makes it finite.
    if training and resampled and samples_per_epoch is not None:
        ds = ds.with_epoch(samples_per_epoch)

    def to_tensor(y):
        # y can be np.ndarray or bytes depending on decoder / version
        if isinstance(y, (bytes, bytearray, memoryview)):
            data = bytes(y)
            try:
                data = gzip.decompress(data)
            except Exception:
                pass
            y = np.load(io.BytesIO(data), allow_pickle=True)

        if not isinstance(y, np.ndarray):
            raise TypeError(f"Expected numpy array or bytes for output.npy, got {type(y)}")

        # Ensure (1,150,218)
        if y.ndim == 2:
            y = y[None, ...]
        elif y.ndim == 3:
            pass
        else:
            raise ValueError(f"Unexpected output.npy shape {y.shape}")

        t = torch.from_numpy(y)
        if t.dtype != torch.float32:
            t = t.float()

        if normalize == "standard":
            t = (t - mean) / (std + 1e-8)

        return t

    ds = (
        ds.to_tuple(output_key)
          .map_tuple(to_tensor)
    )

    dl_kwargs = dict(
        batch_size=None,  # WebDataset already batches
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 2

    loader = DataLoader(
        ds.batched(batch_size, partial=not training),
        **dl_kwargs
    )
    return loader


@torch.no_grad()
def estimate_mean_std(shards, num_batches=50, batch_size=32, num_workers=4):
    """
    Estimate global mean/std over outputs for normalization.
    Uses a subset of batches for speed.
    """
    loader = make_output_only_loader(
        shards=shards,
        batch_size=batch_size,
        num_workers=num_workers,
        training=True,
        shuffle_buffer=2000,
        normalize="none",
        resampled=True,
        samples_per_epoch=num_batches * batch_size,
    )

    s1 = 0.0
    s2 = 0.0
    n = 0

    for i, (y,) in enumerate(loader):
        # y: (B,1,150,218)
        y = y.float()
        s1 += y.sum().item()
        s2 += (y * y).sum().item()
        n += y.numel()
        if i + 1 >= num_batches:
            break

    mean = s1 / max(n, 1)
    var = s2 / max(n, 1) - mean * mean
    std = math.sqrt(max(var, 1e-12))
    return mean, std


# ----------------------------
# Model: CNN Autoencoder
# ----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p),
            nn.GroupNorm(num_groups=8 if out_ch >= 8 else 1, num_channels=out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.net(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=2, p=1, out_pad=(0, 0), dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=k, stride=s, padding=p, output_padding=out_pad
            ),
            nn.GroupNorm(num_groups=8 if out_ch >= 8 else 1, num_channels=out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.net(x)


#------old version: latent space too large

class OutputConvAutoencoder_v1(nn.Module):
    """
    CNN autoencoder for y shaped (B,1,150,218).

    Downsampling:
      150x218 -> 75x109 -> 38x55 -> 19x28 -> 10x14

    Upsampling (exact inversion via output_padding):
      10x14 -> 19x28 -> 38x55 -> 75x109 -> 150x218
    """
    def __init__(self, latent_dim=512, base_ch=32, dropout=0.0):
        super().__init__()
        self.latent_dim = latent_dim

        ch1 = base_ch
        ch2 = base_ch * 2
        ch3 = base_ch * 4
        ch4 = base_ch * 8

        # Encoder
        self.enc1 = nn.Sequential(
            ConvBlock(1, ch1, s=2, dropout=dropout),  # 150x218 -> 75x109
            ConvBlock(ch1, ch1, s=1, dropout=dropout),
        )
        self.enc2 = nn.Sequential(
            ConvBlock(ch1, ch2, s=2, dropout=dropout),  # 75x109 -> 38x55
            ConvBlock(ch2, ch2, s=1, dropout=dropout),
        )
        self.enc3 = nn.Sequential(
            ConvBlock(ch2, ch3, s=2, dropout=dropout),  # 38x55 -> 19x28
            ConvBlock(ch3, ch3, s=1, dropout=dropout),
        )
        self.enc4 = nn.Sequential(
            ConvBlock(ch3, ch4, s=2, dropout=dropout),  # 19x28 -> 10x14
            ConvBlock(ch4, ch4, s=1, dropout=dropout),
        )

        # Bottleneck
        self._h = 10
        self._w = 14
        feat_dim = ch4 * self._h * self._w  # ch4*10*14

        self.to_latent = nn.Linear(feat_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, feat_dim)

        # Decoder: output_padding tuned for exact sizes
        self.dec1 = nn.Sequential(
            DeconvBlock(ch4, ch3, out_pad=(0, 1), dropout=dropout),  # 10x14 -> 19x28
            ConvBlock(ch3, ch3, s=1, dropout=dropout),
        )
        self.dec2 = nn.Sequential(
            DeconvBlock(ch3, ch2, out_pad=(1, 0), dropout=dropout),  # 19x28 -> 38x55
            ConvBlock(ch2, ch2, s=1, dropout=dropout),
        )
        self.dec3 = nn.Sequential(
            DeconvBlock(ch2, ch1, out_pad=(0, 0), dropout=dropout),  # 38x55 -> 75x109
            ConvBlock(ch1, ch1, s=1, dropout=dropout),
        )

        self.up4 = nn.ConvTranspose2d(
            ch1, ch1, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)
        )  # 75x109 -> 150x218
        self.out_proj = nn.Conv2d(ch1, 1, kernel_size=1)

    def encode(self, y):
        x = self.enc1(y)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)  # (B, ch4, 10, 14)
        b = x.shape[0]
        x_flat = x.reshape(b, -1)
        z = self.to_latent(x_flat)
        return z

    def decode(self, z):
        x = self.from_latent(z)
        b = x.shape[0]
        ch4 = x.shape[1] // (self._h * self._w)
        x = x.reshape(b, ch4, self._h, self._w)  # (B, ch4, 10, 14)

        x = self.dec1(x)  # -> (B, ch3, 19, 28)
        x = self.dec2(x)  # -> (B, ch2, 38, 55)
        x = self.dec3(x)  # -> (B, ch1, 75, 109)
        x = self.up4(x)   # -> (B, ch1, 150, 218)
        y_hat = self.out_proj(x)  # -> (B, 1, 150, 218)
        return y_hat

    def forward(self, y):
        z = self.encode(y)
        y_hat = self.decode(z)
        return y_hat, z

class OutputConvAutoencoder(nn.Module):
    """
    CNN autoencoder for y shaped (B,1,150,218).

    Downsampling:
      150x218 -> 75x109 -> 38x55 -> 19x28 -> 10x14

    Upsampling (exact inversion via output_padding):
      10x14 -> 19x28 -> 38x55 -> 75x109 -> 150x218

    Bottleneck shrink:
      (B, ch4, 10, 14) --1x1--> (B, bottleneck_ch, 10, 14) --flatten--> Linear -> latent
      latent --Linear--> (B, bottleneck_ch, 10, 14) --1x1--> (B, ch4, 10, 14)
    """
    def __init__(self, latent_dim=512, base_ch=32, bottleneck_ch=64, dropout=0.0):
        super().__init__()
        self.latent_dim = latent_dim

        ch1 = base_ch
        ch2 = base_ch * 2
        ch3 = base_ch * 4
        ch4 = base_ch * 8

        # Encoder
        self.enc1 = nn.Sequential(
            ConvBlock(1, ch1, s=2, dropout=dropout),   # 150x218 -> 75x109
            ConvBlock(ch1, ch1, s=1, dropout=dropout),
        )
        self.enc2 = nn.Sequential(
            ConvBlock(ch1, ch2, s=2, dropout=dropout), # 75x109 -> 38x55
            ConvBlock(ch2, ch2, s=1, dropout=dropout),
        )
        self.enc3 = nn.Sequential(
            ConvBlock(ch2, ch3, s=2, dropout=dropout), # 38x55 -> 19x28
            ConvBlock(ch3, ch3, s=1, dropout=dropout),
        )
        self.enc4 = nn.Sequential(
            ConvBlock(ch3, ch4, s=2, dropout=dropout), # 19x28 -> 10x14
            ConvBlock(ch4, ch4, s=1, dropout=dropout),
        )

        # Bottleneck spatial size after encoder (fixed by architecture)
        self._h = 10
        self._w = 14

        # ---------
        # Bottleneck shrink (1x1 convs)
        # ---------
        if bottleneck_ch <= 0:
            raise ValueError("bottleneck_ch must be a positive integer.")
        self.bottleneck_ch = bottleneck_ch

        # Reduce channels before flattening to shrink Linear layers
        self.pre_latent = nn.Sequential(
            nn.Conv2d(ch4, bottleneck_ch, kernel_size=1, bias=True),
            nn.GroupNorm(num_groups=8 if bottleneck_ch >= 8 else 1, num_channels=bottleneck_ch),
            nn.GELU(),
        )

        # Restore channels after unflattening
        self.post_latent = nn.Sequential(
            nn.Conv2d(bottleneck_ch, ch4, kernel_size=1, bias=True),
            nn.GroupNorm(num_groups=8 if ch4 >= 8 else 1, num_channels=ch4),
            nn.GELU(),
        )

        feat_dim = bottleneck_ch * self._h * self._w  # bottleneck_ch * 10 * 14

        self.to_latent = nn.Linear(feat_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, feat_dim)

        # Decoder: output_padding tuned for exact sizes
        self.dec1 = nn.Sequential(
            DeconvBlock(ch4, ch3, out_pad=(0, 1), dropout=dropout),  # 10x14 -> 19x28
            ConvBlock(ch3, ch3, s=1, dropout=dropout),
        )
        self.dec2 = nn.Sequential(
            DeconvBlock(ch3, ch2, out_pad=(1, 0), dropout=dropout),  # 19x28 -> 38x55
            ConvBlock(ch2, ch2, s=1, dropout=dropout),
        )
        self.dec3 = nn.Sequential(
            DeconvBlock(ch2, ch1, out_pad=(0, 0), dropout=dropout),  # 38x55 -> 75x109
            ConvBlock(ch1, ch1, s=1, dropout=dropout),
        )

        self.up4 = nn.ConvTranspose2d(
            ch1, ch1, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)
        )  # 75x109 -> 150x218
        self.out_proj = nn.Conv2d(ch1, 1, kernel_size=1)

    def encode(self, y):
        # y: (B,1,150,218)
        x = self.enc1(y)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)              # (B, ch4, 10, 14)

        x = self.pre_latent(x)        # (B, bottleneck_ch, 10, 14)
        b = x.shape[0]
        x_flat = x.reshape(b, -1)     # (B, bottleneck_ch*10*14)
        z = self.to_latent(x_flat)    # (B, latent_dim)
        return z

    def decode(self, z):
        # z: (B, latent_dim)
        x = self.from_latent(z)       # (B, bottleneck_ch*10*14)
        b = x.shape[0]
        x = x.reshape(b, self.bottleneck_ch, self._h, self._w)  # (B, bottleneck_ch,10,14)

        x = self.post_latent(x)       # (B, ch4, 10, 14)

        x = self.dec1(x)              # -> (B, ch3, 19, 28)
        x = self.dec2(x)              # -> (B, ch2, 38, 55)
        x = self.dec3(x)              # -> (B, ch1, 75, 109)
        x = self.up4(x)               # -> (B, ch1, 150, 218)
        y_hat = self.out_proj(x)      # -> (B, 1, 150, 218)
        return y_hat

    def forward(self, y):
        z = self.encode(y)
        y_hat = self.decode(z)
        return y_hat, z


# ----------------------------
# Training / Eval
# ----------------------------
def train_one_epoch(model, loader, optimizer, scaler, device, loss_fn, log_every=200):
    model.train()
    running = 0.0
    n_samples = 0

    for step, (y,) in enumerate(loader, start=1):
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            y_hat, _ = model(y)
            loss = loss_fn(y_hat, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = y.size(0)
        running += loss.item() * bs
        n_samples += bs

        if log_every and (step % log_every == 0):
            avg = running / max(n_samples, 1)
            print(f"[TRAIN] step={step} batch_loss={loss.item():.6f} avg_loss={avg:.6f}", flush=True)

    return running / max(n_samples, 1)



@torch.no_grad()
def evaluate(model, loader, device, loss_fn, max_steps=None):
    model.eval()
    running = 0.0
    n_samples = 0

    for step, (y,) in enumerate(loader, start=1):
        y = y.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            y_hat, _ = model(y)
            loss = loss_fn(y_hat, y)

        bs = y.size(0)
        running += loss.item() * bs
        n_samples += bs

        if max_steps is not None and step >= max_steps:
            break

    return running / max(n_samples, 1)


def save_checkpoint(path, model, optimizer, epoch, mean, std, args):
    ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "mean": mean,
        "std": std,
        "args": vars(args),
    }
    torch.save(ckpt, path)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--prepared_wds", default="/opt/dlami/nvme/data/digital_twin/20260123/prepared_wds", help="Path to prepared_wds root")
    ap.add_argument("--out_dir", default="/opt/dlami/nvme/data/digital_twin/20260123/checkpoints_excluded", help="Where to save checkpoints/logs")

    # Random split (default)
    ap.add_argument("--split_mode", choices=["shards"], default="shards")
    ap.add_argument("--train_frac", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=123)

    # model
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)

    # training
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
 
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--shuffle_buffer", type=int, default=10000)

    # resampling control (optional)
    ap.add_argument("--resampled", action="store_true", help="Use WebDataset resampling for training")
    ap.add_argument("--samples_per_epoch", type=int, default=None,
                    help="If --resampled, limit epoch size to this many samples (recommended).")
    ap.add_argument("--val_max_steps", type=int, default=None,
                    help="Optional: limit validation to N steps for speed.")

    # normalization
    ap.add_argument("--normalize", choices=["none", "standard"], default="standard")
    ap.add_argument("--norm_batches", type=int, default=50)

    # loss
    ap.add_argument("--loss", choices=["mse", "huber"], default="huber")
    ap.add_argument("--huber_delta", type=float, default=1.0)

    args = ap.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # Random shard split
    all_shards = list_shards(args.prepared_wds, pattern="data-*.tar")
    train_shards, val_shards = split_by_shards(all_shards, seed=args.seed, train_frac=args.train_frac)
    print(f"[INFO] total shards: {len(all_shards)}")
    print(f"[INFO] train shards:  {len(train_shards)}")
    print(f"[INFO] val shards:    {len(val_shards)}")

    # Estimate normalization
    mean, std = 0.0, 1.0
    if args.normalize == "standard":
        print("[INFO] estimating mean/std from training shards ...")
        mean, std = estimate_mean_std(
            train_shards,
            num_batches=args.norm_batches,
            batch_size=min(args.batch_size, 64),
            num_workers=min(args.num_workers, 4),
        )
        print(f"[INFO] mean={mean:.6f} std={std:.6f}")

    # Loaders
    train_loader = make_output_only_loader(
        train_shards,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        training=True,
        shuffle_buffer=args.shuffle_buffer,
        normalize=args.normalize,
        mean=mean,
        std=std,
        resampled=args.resampled,
        samples_per_epoch=args.samples_per_epoch,
    )

    
    
    val_loader = make_output_only_loader(
        val_shards,
        batch_size=args.batch_size,
        num_workers=max(1, args.num_workers // 2),
        training=False,
        shuffle_buffer=0,
        normalize=args.normalize,
        mean=mean,
        std=std,
        resampled=False,
        samples_per_epoch=None,
    )

    # Model
    model = OutputConvAutoencoder(
        latent_dim=args.latent_dim,
        base_ch=args.base_ch,
        dropout=args.dropout,
    ).to(device)

    # Loss
    loss_fn = nn.MSELoss() if args.loss == "mse" else nn.HuberLoss(delta=args.huber_delta)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val = float("inf")

    if args.resampled and args.samples_per_epoch is None:
        print("[WARN] --resampled enabled but --samples_per_epoch is None. "
              "If your epochs never finish, set --samples_per_epoch (e.g., 200000).")

    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, scaler, device, loss_fn)
        va = evaluate(model, val_loader, device, loss_fn, max_steps=args.val_max_steps)

        print(f"Epoch {epoch:03d}/{args.epochs}  train_loss={tr:.6f}  val_loss={va:.6f}")

        save_checkpoint(out_dir / "last_dim512.pt", model, optimizer, epoch, mean, std, args)

        if va < best_val:
            best_val = va
            save_checkpoint(out_dir / "best_dim512.pt", model, optimizer, epoch, mean, std, args)
            print(f"[INFO] new best: {best_val:.6f} (saved best_dim512.pt)")

    print("[DONE] training complete.")
    print(f"Best val loss: {best_val:.6f}")
    print(f"Checkpoints saved to: {out_dir}")


if __name__ == "__main__":
    main()
