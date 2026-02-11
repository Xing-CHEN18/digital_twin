#!/usr/bin/env python3
"""
train_student_latent_decoder_scratch_v03.py

- Optimizations: torch.compile, cudnn.benchmark, TF32
- Fixes crash where val_workers > val_shards
- Retains high-performance profiling
"""

import argparse
import gzip
import io
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import webdataset as wds

from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    OutputConvAutoencoder,
    estimate_mean_std,
)

# -------------------------------------------------
# Profiling Utils
# -------------------------------------------------
class PerformanceMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

# -------------------------------------------------
# Data loader
# -------------------------------------------------
def make_input_output_loader(
    shards,
    batch_size,
    num_workers,
    training,
    shuffle_buffer,
    input_key="input.npy.gz",
    output_key="output.npy.gz",
    normalize_y="none",
    y_mean=0.0,
    y_std=1.0,
):
    ds = wds.WebDataset(shards, resampled=False, shardshuffle=False)
    if training and shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)

    def decode(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            data = bytes(x)
            try:
                data = gzip.decompress(data)
            except Exception:
                pass
            x = np.load(io.BytesIO(data), allow_pickle=True)
        return x

    def prep_x(x):
        x = decode(x)
        if x.ndim == 2:
            x = x[None]
        return torch.from_numpy(x).float().clamp(0, 255) / 255.0

    def prep_y(y):
        y = decode(y)
        if y.ndim == 2:
            y = y[None]
        t = torch.from_numpy(y).float()
        if normalize_y == "standard":
            t = (t - y_mean) / (y_std + 1e-8)
        return t

    ds = ds.to_tuple(input_key, output_key).map_tuple(prep_x, prep_y)

    dl_kwargs = dict(
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 4

    return DataLoader(
        ds.batched(batch_size, partial=not training),
        **dl_kwargs
    )

# -------------------------------------------------
# Student network
# -------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)

        self.skip = None
        if stride != 1 or in_c != out_c:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        i = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.skip is not None:
            i = self.skip(i)
        return self.act(x + i)

class ResNet18LatentRegressor(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._layer(64, 64, 2, 1)
        self.layer2 = self._layer(64, 128, 2, 2)
        self.layer3 = self._layer(128, 256, 2, 2)
        self.layer4 = self._layer(256, 512, 2, 2)

        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, latent_dim)

    def _layer(self, in_c, out_c, n, stride):
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_c, out_c))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.pool(self.act(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg(x).flatten(1)
        return self.fc(x)

# -------------------------------------------------
# Training Function (Profiled)
# -------------------------------------------------
def train_one_epoch_profiled(student, optimized_decoder, loader, optimizer, scaler, device, loss_fn, grad_clip, log_every=50):
    # Note: student and optimized_decoder are already compiled/optimized
    
    batch_time = PerformanceMeter()
    data_time = PerformanceMeter()
    losses = PerformanceMeter()
    
    end = time.time()
    
    for step, (x, y) in enumerate(loader, start=1):
        data_dt = time.time() - end
        data_time.update(data_dt)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        bs = x.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
            # Use compiled student
            z = student(x)
            # Use compiled decoder function
            y_hat = optimized_decoder(z)
            loss = loss_fn(y_hat, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        
        # Clip grads
        params = []
        for group in optimizer.param_groups:
            params.extend(group['params'])
        torch.nn.utils.clip_grad_norm_(params, grad_clip)
        
        scaler.step(optimizer)
        scaler.update()
        
        if device.type == 'cuda':
            torch.cuda.synchronize()

        losses.update(loss.item(), bs)

        batch_dt = time.time() - end
        batch_time.update(batch_dt)
        end = time.time()

        if log_every and (step % log_every == 0):
            samples_per_sec = bs / batch_time.val
            print(
                f"[Step {step:04d}] "
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f}) | "
                f"Data {data_time.val:.3f} ({data_time.avg:.3f}) | "
                f"Speed {samples_per_sec:.1f} samples/s | "
                f"Loss {losses.val:.4f}",
                flush=True
            )

    return losses.avg

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--ae_base_ch", type=int, default=32)
    ap.add_argument("--ae_bottleneck_ch", type=int, default=64)
    ap.add_argument("--ae_dropout", type=float, default=0.0)
    ap.add_argument("--normalize_y", choices=["none", "standard"], default="standard")
    ap.add_argument("--y_stat_batches", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--scheduler", choices=["none", "plateau"], default="none")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_buffer", type=int, default=5000)
    ap.add_argument("--train_frac", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--log_every", type=int, default=50)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # OPTIMIZATION: Hardware Flags
    # -------------------------------------------------
    print("[INFO] Enabling hardware optimizations (TF32, CUDNN Benchmark)...")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    shards = list_shards(args.prepared_wds)
    train_shards, val_shards = split_by_shards(shards, args.seed, args.train_frac)
    print(f"[INFO] Train shards: {len(train_shards)} | Val shards: {len(val_shards)}")

    y_mean, y_std = 0.0, 1.0
    if args.normalize_y == "standard":
        print("[INFO] Estimating y mean/std from training shards ...")
        y_mean, y_std = estimate_mean_std(
            train_shards,
            num_batches=args.y_stat_batches,
            batch_size=min(args.batch_size, 64),
            num_workers=min(args.num_workers, 4),
        )
        print(f"[INFO] y_mean={y_mean:.6f} y_std={y_std:.6f}")

    train_loader = make_input_output_loader(
        train_shards, args.batch_size, args.num_workers, True, args.shuffle_buffer,
        normalize_y=args.normalize_y, y_mean=y_mean, y_std=y_std,
    )
    
    val_workers = min(args.num_workers, len(val_shards))
    if val_workers < args.num_workers:
        print(f"[INFO] Reduced validation workers from {args.num_workers} to {val_workers} (matching shards)")

    val_loader = make_input_output_loader(
        val_shards, args.batch_size, val_workers, False, 0,
        normalize_y=args.normalize_y, y_mean=y_mean, y_std=y_std,
    )

    # Setup Models
    student = ResNet18LatentRegressor(args.latent_dim).to(device)
    ae = OutputConvAutoencoder(
        latent_dim=args.latent_dim,
        base_ch=args.ae_base_ch,
        bottleneck_ch=args.ae_bottleneck_ch,
        dropout=args.ae_dropout,
    ).to(device)

    # -------------------------------------------------
    # OPTIMIZATION: Compile
    # -------------------------------------------------
    print("[INFO] Compiling models with torch.compile() ... (First step will be slow)")
    # 1. Compile Student (standard forward)
    student = torch.compile(student)
    # 2. Compile Decoder part specifically (since we don't call ae.forward)
    optimized_decoder = torch.compile(ae.decode)

    # Optimizer
    decode_prefixes = ("from_latent", "post_latent", "dec", "up4", "out_proj")
    ae_decode_params = [
        p for n, p in ae.named_parameters()
        if any(n.startswith(pfx) for pfx in decode_prefixes)
    ]
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + ae_decode_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-2, total_iters=args.warmup_epochs
    )
    plateau_scheduler = None
    if args.scheduler == "plateau":
        plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=6, factor=0.5, min_lr=1e-6
        )

    loss_fn = nn.HuberLoss()

    best_val = float("inf")

    print("[INFO] Starting training...")
    for epoch in range(1, args.epochs + 1):
        
        tr_loss = train_one_epoch_profiled(
            student, optimized_decoder, train_loader, optimizer, scaler, device, loss_fn, 
            args.grad_clip, log_every=args.log_every
        )

        # Validation (use compiled models too)
        student.eval()
        ae.eval()
        va_loss = 0.0
        n = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                    z = student(x)
                    y_hat = optimized_decoder(z)
                    loss = loss_fn(y_hat, y)
                va_loss += loss.item() * x.size(0)
                n += x.size(0)

        va_loss /= max(n, 1)

        print(f"Epoch {epoch:03d} train_avg={tr_loss:.6f} val_avg={va_loss:.6f}")

        if epoch <= args.warmup_epochs:
            warmup_scheduler.step()
        elif plateau_scheduler is not None:
            plateau_scheduler.step(va_loss)

        # Note: We save the ORIGINAL ae, not the compiled wrapper
        torch.save(
            {
                "student": student.state_dict(), # compiled model state_dict is usually fine, but handles params
                "ae": ae.state_dict(),
                "epoch": epoch,
                "val_loss": va_loss,
                "y_mean": y_mean,
                "y_std": y_std,
            },
            out_dir / "last.pt",
        )

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "student": student.state_dict(),
                    "ae": ae.state_dict(),
                    "epoch": epoch,
                    "best_val": best_val,
                    "y_mean": y_mean,
                    "y_std": y_std,
                },
                out_dir / "best.pt",
            )

    print(f"[DONE] Best val loss: {best_val:.6f}")

if __name__ == "__main__":
    main()