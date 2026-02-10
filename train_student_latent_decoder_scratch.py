#!/usr/bin/env python3
"""
train_student_latent_decoder_scratch.py

TRUE scratch end-to-end training:
  x -> student(x) -> z -> decoder(z) -> y_hat

- No AE checkpoint
- Decoder + student trained from random init
- Reconstruction loss only
- Explicit y normalization via CLI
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

from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    OutputConvAutoencoder,
)

# -------------------------------------------------
# Data loader
# -------------------------------------------------
def make_input_output_loader(
    shards,
    batch_size,
    num_workers,
    training,
    shuffle_buffer,
    input_key="input.npy",
    output_key="output.npy",
):
    ds = wds.WebDataset(shards, resampled=False, shardshuffle=False)
    if training and shuffle_buffer > 0:
        ds = ds.shuffle(shuffle_buffer)

    def decode(x):
        if isinstance(x, (bytes, bytearray, memoryview)):
            x = np.load(io.BytesIO(x))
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
        return torch.from_numpy(y).float()

    ds = ds.decode().to_tuple(input_key, output_key).map_tuple(prep_x, prep_y)

    return DataLoader(
        ds.batched(batch_size, partial=not training),
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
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

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--scheduler", choices=["none", "plateau"], default="none")

    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_buffer", type=int, default=5000)
    ap.add_argument("--train_frac", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = list_shards(args.prepared_wds)
    train_shards, val_shards = split_by_shards(shards, args.seed, args.train_frac)

    train_loader = make_input_output_loader(
        train_shards, args.batch_size, args.num_workers, True, args.shuffle_buffer
    )
    val_loader = make_input_output_loader(
        val_shards, args.batch_size, args.num_workers, False, 0
    )

    # Models
    student = ResNet18LatentRegressor(args.latent_dim).to(device)
    ae = OutputConvAutoencoder(
        latent_dim=args.latent_dim,
        base_ch=args.ae_base_ch,
        bottleneck_ch=args.ae_bottleneck_ch,
        dropout=args.ae_dropout,
    ).to(device)

    # Freeze encoder forever
    for p in ae.parameters():
        p.requires_grad_(True)
    for name, p in ae.named_parameters():
        if name.startswith("enc"):
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(p for p in ae.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=6, factor=0.5, min_lr=1e-6, verbose=True
        )

    loss_fn = nn.HuberLoss()

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        student.train()
        ae.train()

        tr_loss = 0.0
        n = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            z = student(x)
            y_hat = ae.decode(z)
            loss = loss_fn(y_hat, y)

            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * x.size(0)
            n += x.size(0)

        tr_loss /= n

        # Validation
        student.eval()
        ae.eval()
        va_loss = 0.0
        n = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                z = student(x)
                y_hat = ae.decode(z)
                loss = loss_fn(y_hat, y)
                va_loss += loss.item() * x.size(0)
                n += x.size(0)

        va_loss /= n

        print(f"Epoch {epoch:03d} train={tr_loss:.6f} val={va_loss:.6f}")

        if scheduler is not None:
            scheduler.step(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "student": student.state_dict(),
                    "ae": ae.state_dict(),
                    "epoch": epoch,
                    "best_val": best_val,
                },
                out_dir / "best.pt",
            )

    print(f"[DONE] Best val loss: {best_val:.6f}")

if __name__ == "__main__":
    main()
