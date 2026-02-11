#!/usr/bin/env python3
"""
train_input_to_latent_v2.py

Student model: input image -> latent z (AE encoder target)
Optionally adds a decoded-space loss:
  L = L_latent(z_hat, z_target_normed) + alpha * L_decoded(ae.decode(z_hat_raw), y_in)

Where:
- y_in is the AE's expected input space (normalized if AE trained with standardization)
- z_target_normed is optionally z-normalized (mean_z/std_z) if --normalize_z
- z_hat_raw is z_hat unnormalized back to AE latent space before decoding (if --normalize_z)

This script is a fully merged version of your train_input_to_latent.py with decoded-space loss.
"""

import argparse
import io
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import webdataset as wds

# ------------------------------------------------------------
# Import from your AE training script
# ------------------------------------------------------------
from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    ConvBlock,      # kept for compatibility / reference
    DeconvBlock,    # kept for compatibility / reference
    OutputConvAutoencoder,
)


# ----------------------------
# WebDataset loader: (input.npy, output.npy)
# ----------------------------
def make_input_output_loader(
    shards,
    batch_size: int,
    num_workers: int,
    training: bool,
    shuffle_buffer: int,
    input_key: str = "input.npy",
    output_key: str = "output.npy",
    clamp_input_0_255: bool = True,
    normalize_input_01: bool = True,
):
    """
    Returns batches:
      x: (B,1,280,280) float32
      y: (B,1,150,218) float32   (NOT normalized here; normalization uses AE ckpt mean/std later)
    """
    ds = wds.WebDataset(shards, resampled=False, shardshuffle=False)

    if training and shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)

    def decode_npy(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            x = np.load(io.BytesIO(x))
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected np.ndarray or bytes, got {type(x)}")
        return x

    def prep_input(x):
        x = decode_npy(x)
        if x.ndim == 2:
            x = x[None, ...]  # (1,H,W)
        elif x.ndim != 3:
            raise ValueError(f"Unexpected input.npy shape: {x.shape}")

        t = torch.from_numpy(x).float()

        if clamp_input_0_255:
            t = torch.clamp(t, min=0.0, max=255.0)

        if normalize_input_01:
            t = t / 255.0

        return t  # (1,280,280)

    def prep_output(y):
        y = decode_npy(y)
        if y.ndim == 2:
            y = y[None, ...]  # (1,150,218)
        elif y.ndim != 3:
            raise ValueError(f"Unexpected output.npy shape: {y.shape}")

        t = torch.from_numpy(y).float()
        return t  # (1,150,218)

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
        ds.batched(batch_size, partial=not training),
        **dl_kwargs,
    )
    return loader


# ----------------------------
# ResNet-18 (1-channel) + 2-layer MLP head
# ----------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.act(out + identity)
        return out


class ResNet18LatentRegressor(nn.Module):
    def __init__(self, in_ch=1, latent_dim=512, head_hidden=1024, head_dropout=0.1, use_layernorm=False):
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        head = [nn.Linear(512, head_hidden)]
        if use_layernorm:
            head.append(nn.LayerNorm(head_hidden))
        head.append(nn.GELU())
        if head_dropout and head_dropout > 0:
            head.append(nn.Dropout(head_dropout))
        head.append(nn.Linear(head_hidden, latent_dim))
        self.head = nn.Sequential(*head)

    def _make_layer(self, planes, blocks, stride):
        layers = [BasicBlock(self.inplanes, planes, stride=stride)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B,1,280,280)
        x = self.maxpool(self.act(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)   # (B,512)
        z = self.head(x)              # (B,latent_dim)
        return z


# ----------------------------
# Latent stats for normalization (optional)
# ----------------------------
@torch.no_grad()
def estimate_z_mean_std(ae, loader, device, mean_y, std_y, normalize_y: str, num_batches=200):
    s1 = None
    s2 = None
    n = 0

    for i, (x, y) in enumerate(loader):
        y = y.to(device, non_blocking=True)

        if normalize_y == "standard":
            y_in = (y - mean_y) / (std_y + 1e-8)
        else:
            y_in = y

        z = ae.encode(y_in).float()  # (B, latent_dim)

        if s1 is None:
            s1 = z.sum(dim=0)
            s2 = (z * z).sum(dim=0)
        else:
            s1 += z.sum(dim=0)
            s2 += (z * z).sum(dim=0)

        n += z.shape[0]
        if i + 1 >= num_batches:
            break

    mean_z = s1 / max(n, 1)
    var_z = s2 / max(n, 1) - mean_z * mean_z
    std_z = torch.sqrt(torch.clamp(var_z, min=1e-12))
    return mean_z, std_z


def _y_to_ae_space(y, normalize_y: str, mean_y: float, std_y: float):
    if normalize_y == "standard":
        return (y - mean_y) / (std_y + 1e-8)
    return y


def _unnorm_z(z_norm, mean_z, std_z):
    # z_norm -> raw latent
    if mean_z is None or std_z is None:
        return z_norm
    return z_norm * (std_z + 1e-8) + mean_z


def _norm_z(z_raw, mean_z, std_z):
    # raw latent -> normalized latent
    if mean_z is None or std_z is None:
        return z_raw
    return (z_raw - mean_z) / (std_z + 1e-8)


# ----------------------------
# Training / Eval
# ----------------------------
def train_one_epoch(
    model, ae, loader, optimizer, scaler, device,
    mean_y, std_y, normalize_y: str,
    mean_z, std_z,
    loss_lat_fn,
    use_decoded_loss: bool,
    decoded_loss_weight: float,
    loss_y_fn,
    log_every=200,
):
    model.train()
    ae.eval()

    running = 0.0
    n_samples = 0

    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)  # (B,1,280,280)
        y = y.to(device, non_blocking=True)  # (B,1,150,218)

        # Target y in AE space
        y_in = _y_to_ae_space(y, normalize_y=normalize_y, mean_y=mean_y, std_y=std_y)

        # Teacher latent target (optionally normalized)
        with torch.no_grad():
            z_t_raw = ae.encode(y_in).float()
            z_t = _norm_z(z_t_raw, mean_z, std_z)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            z_hat = model(x)  # student output matches z_t space (normalized if mean_z/std_z provided)
            loss_lat = loss_lat_fn(z_hat, z_t)
            loss = loss_lat

            loss_dec = None
            if use_decoded_loss:
                # decode requires raw latent
                z_hat_raw = _unnorm_z(z_hat, mean_z, std_z)
                y_hat = ae.decode(z_hat_raw)
                loss_dec = loss_y_fn(y_hat, y_in)
                loss = loss + decoded_loss_weight * loss_dec

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        running += loss.item() * bs
        n_samples += bs

        if log_every and (step % log_every == 0):
            avg = running / max(n_samples, 1)
            if use_decoded_loss and loss_dec is not None:
                print(
                    f"[TRAIN] step={step} avg_loss={avg:.6f} "
                    f"(lat={loss_lat.item():.6f} dec={loss_dec.item():.6f} w={decoded_loss_weight})",
                    flush=True
                )
            else:
                print(f"[TRAIN] step={step} avg_loss={avg:.6f} (lat={loss_lat.item():.6f})", flush=True)

    return running / max(n_samples, 1)


@torch.no_grad()
def evaluate(
    model, ae, loader, device,
    mean_y, std_y, normalize_y: str,
    mean_z, std_z,
    loss_lat_fn,
    use_decoded_loss: bool,
    decoded_loss_weight: float,
    loss_y_fn,
    max_steps=None,
):
    model.eval()
    ae.eval()

    running = 0.0
    n_samples = 0

    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        y_in = _y_to_ae_space(y, normalize_y=normalize_y, mean_y=mean_y, std_y=std_y)

        z_t_raw = ae.encode(y_in).float()
        z_t = _norm_z(z_t_raw, mean_z, std_z)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            z_hat = model(x)
            loss_lat = loss_lat_fn(z_hat, z_t)
            loss = loss_lat

            if use_decoded_loss:
                z_hat_raw = _unnorm_z(z_hat, mean_z, std_z)
                y_hat = ae.decode(z_hat_raw)
                loss_dec = loss_y_fn(y_hat, y_in)
                loss = loss + decoded_loss_weight * loss_dec

        bs = x.size(0)
        running += loss.item() * bs
        n_samples += bs

        if max_steps is not None and step >= max_steps:
            break

    return running / max(n_samples, 1)


def save_checkpoint(path, model, optimizer, scaler, scheduler, epoch, best_val, args, mean_z, std_z):
    ckpt = {
        "epoch": epoch,
        "best_val": best_val,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "args": vars(args),
        "mean_z": None if mean_z is None else mean_z.detach().cpu(),
        "std_z": None if std_z is None else std_z.detach().cpu(),
    }
    torch.save(ckpt, path)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--ae_ckpt", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--train_frac", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=123)

    ap.add_argument("--input_key", type=str, default="input.npy")
    ap.add_argument("--output_key", type=str, default="output.npy")

    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--head_hidden", type=int, default=1024)
    ap.add_argument("--head_dropout", type=float, default=0.1)
    ap.add_argument("--use_layernorm", action="store_true")

    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_buffer", type=int, default=5000)

    ap.add_argument("--loss", choices=["mse", "huber"], default="huber")
    ap.add_argument("--huber_delta", type=float, default=1.0)

    ap.add_argument("--normalize_z", action="store_true")
    ap.add_argument("--z_stat_batches", type=int, default=200)

    ap.add_argument("--val_max_steps", type=int, default=None)

    # Input scaling options
    ap.add_argument("--no_clamp_input", action="store_true", help="Disable clamping input to [0,255]")
    ap.add_argument("--no_norm01_input", action="store_true", help="Disable dividing input by 255")

    ap.add_argument("--resume", type=str, default=None, help="Path to student checkpoint to resume (best.pt/last.pt)")
    ap.add_argument("--scheduler", choices=["none", "plateau"], default="plateau")
    ap.add_argument("--plateau_factor", type=float, default=0.5)
    ap.add_argument("--plateau_patience", type=int, default=3)
    ap.add_argument("--min_lr", type=float, default=1e-6)

    # ----------------------------
    # Decoded-space loss options
    # ----------------------------
    ap.add_argument("--decoded_loss", action="store_true",
                    help="Add decoded-space loss: loss_y(ae.decode(z_hat_raw), y_in)")
    ap.add_argument("--decoded_loss_weight", type=float, default=0.1,
                    help="Weight (alpha) for decoded-space term")
    ap.add_argument("--decoded_loss_type", choices=["mse", "huber"], default="mse",
                    help="Loss type for decoded-space term")
    ap.add_argument("--decoded_huber_delta", type=float, default=1.0,
                    help="Huber delta for decoded-space term (if used)")

    args = ap.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # Load AE checkpoint (teacher)
    ae_ckpt = torch.load(args.ae_ckpt, map_location=device)
    ae_args = ae_ckpt.get("args", {})

    mean_y = float(ae_ckpt.get("mean", 0.0))
    std_y = float(ae_ckpt.get("std", 1.0))
    normalize_y = ae_args.get("normalize", "standard")  # "standard" or "none"

    ae_model = OutputConvAutoencoder(
        latent_dim=int(ae_args.get("latent_dim", args.latent_dim)),
        base_ch=int(ae_args.get("base_ch", 32)),
        bottleneck_ch=int(ae_args.get("bottleneck_ch", 64)),
        dropout=float(ae_args.get("dropout", 0.0)),
    ).to(device)

    ae_model.load_state_dict(ae_ckpt["model"], strict=True)
    ae_model.eval()
    for p in ae_model.parameters():
        p.requires_grad_(False)

    print(f"[INFO] loaded AE ckpt epoch={ae_ckpt.get('epoch', 'NA')}")
    print(f"[INFO] AE normalize_y={normalize_y} mean_y={mean_y:.6f} std_y={std_y:.6f}")
    print(f"[INFO] AE latent_dim={ae_model.latent_dim}")

    # Shard split
    #all_shards = list_shards(args.prepared_wds, pattern="data-*.tar")
    EXCLUDED_DIRS = {"twinData0000", "twinData0001", "twinData0002"}

    all_shards = list_shards(
        args.prepared_wds,
        pattern="data-*.tar",
        exclude_dirs=EXCLUDED_DIRS,
    )

    train_shards, val_shards = split_by_shards(all_shards, seed=args.seed, train_frac=args.train_frac)

    print(f"[INFO] total shards after exclusion:", len(all_shards))
    print(f"[INFO] train shards:  {len(train_shards)}")
    print(f"[INFO] val shards:    {len(val_shards)}")

    #print(f"[INFO] total shards after exclusion:", len(all_shards))
    

    # Loaders
    train_loader = make_input_output_loader(
        train_shards,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        training=True,
        shuffle_buffer=args.shuffle_buffer,
        input_key=args.input_key,
        output_key=args.output_key,
        clamp_input_0_255=(not args.no_clamp_input),
        normalize_input_01=(not args.no_norm01_input),
    )
    val_loader = make_input_output_loader(
        val_shards,
        batch_size=args.batch_size,
        num_workers=max(1, args.num_workers // 2),
        training=False,
        shuffle_buffer=0,
        input_key=args.input_key,
        output_key=args.output_key,
        clamp_input_0_255=(not args.no_clamp_input),
        normalize_input_01=(not args.no_norm01_input),
    )

    # Student model
    model = ResNet18LatentRegressor(
        in_ch=1,
        latent_dim=args.latent_dim,
        head_hidden=args.head_hidden,
        head_dropout=args.head_dropout,
        use_layernorm=args.use_layernorm,
    ).to(device)

    # Latent loss
    loss_lat_fn = nn.MSELoss() if args.loss == "mse" else nn.HuberLoss(delta=args.huber_delta)

    # Decoded loss
    if args.decoded_loss_type == "mse":
        loss_y_fn = nn.MSELoss()
    else:
        loss_y_fn = nn.HuberLoss(delta=args.decoded_huber_delta)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            min_lr=args.min_lr,
            verbose=True,
        )

    start_epoch = 1
    best_val = float("inf")

    if args.resume is not None:
        print(f"[INFO] resuming from: {args.resume}", flush=True)
        ck = torch.load(args.resume, map_location=device)

        model.load_state_dict(ck["model"], strict=True)

        if "optimizer" in ck and ck["optimizer"] is not None:
            optimizer.load_state_dict(ck["optimizer"])

        if "scaler" in ck and ck["scaler"] is not None:
            scaler.load_state_dict(ck["scaler"])

        if scheduler is not None and ("scheduler" in ck) and (ck["scheduler"] is not None):
            scheduler.load_state_dict(ck["scheduler"])
            
        if "ae" in ck:
            ae.load_state_dict(ck["ae"], strict=True)


        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val = float(ck.get("best_val", best_val))

        # Optional: override LR at resume (recommended when fine-tuning)
        if args.lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr

        print(f"[INFO] start_epoch={start_epoch} best_val={best_val:.6f}", flush=True)
        print(f"[INFO] current lr={optimizer.param_groups[0]['lr']:.6e}", flush=True)
    else:
        print(f"[INFO] starting fresh, lr={optimizer.param_groups[0]['lr']:.6e}", flush=True)

    # Optional z normalization stats
    mean_z = std_z = None
    if args.normalize_z:
        print("[INFO] estimating z_mean/z_std from training data ...")
        mean_z, std_z = estimate_z_mean_std(
            ae=ae_model,
            loader=train_loader,
            device=device,
            mean_y=mean_y,
            std_y=std_y,
            normalize_y=normalize_y,
            num_batches=args.z_stat_batches,
        )
        mean_z = mean_z.to(device)
        std_z = std_z.to(device)
        print(f"[INFO] z stats estimated (dim={mean_z.numel()})")

    # Main training loop
    for epoch in range(start_epoch, args.epochs + 1):
        tr = train_one_epoch(
            model=model,
            ae=ae_model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            mean_y=mean_y,
            std_y=std_y,
            normalize_y=normalize_y,
            mean_z=mean_z,
            std_z=std_z,
            loss_lat_fn=loss_lat_fn,
            use_decoded_loss=args.decoded_loss,
            decoded_loss_weight=args.decoded_loss_weight,
            loss_y_fn=loss_y_fn,
            log_every=200,
        )

        va = evaluate(
            model=model,
            ae=ae_model,
            loader=val_loader,
            device=device,
            mean_y=mean_y,
            std_y=std_y,
            normalize_y=normalize_y,
            mean_z=mean_z,
            std_z=std_z,
            loss_lat_fn=loss_lat_fn,
            use_decoded_loss=args.decoded_loss,
            decoded_loss_weight=args.decoded_loss_weight,
            loss_y_fn=loss_y_fn,
            max_steps=args.val_max_steps,
        )

        if scheduler is not None:
            scheduler.step(va)

        lr_now = optimizer.param_groups[0]["lr"]
        if args.decoded_loss:
            print(
                f"Epoch {epoch:03d}/{args.epochs}  train_loss={tr:.6f}  val_loss={va:.6f}  "
                f"lr={lr_now:.3e}  decoded_w={args.decoded_loss_weight}",
                flush=True
            )
        else:
            print(
                f"Epoch {epoch:03d}/{args.epochs}  train_loss={tr:.6f}  val_loss={va:.6f}  lr={lr_now:.3e}",
                flush=True
            )

        # Save last
        save_checkpoint(
            out_dir / "last.pt",
            model,
            optimizer,
            scaler,
            scheduler,
            epoch,
            best_val,
            args,
            mean_z,
            std_z,
        )

        # Save best
        if va < best_val:
            best_val = va
            save_checkpoint(
                out_dir / "best.pt",
                model,
                optimizer,
                scaler,
                scheduler,
                epoch,
                best_val,
                args,
                mean_z,
                std_z,
            )
            print(f"[INFO] new best: {best_val:.6f} (saved best.pt)", flush=True)

    print("[DONE] training complete.")
    print(f"Best val loss: {best_val:.6f}")
    print(f"Checkpoints saved to: {out_dir}")


if __name__ == "__main__":
    main()
