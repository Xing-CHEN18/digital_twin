#!/usr/bin/env python3
"""
train_e2e_scratch.py

End-to-end time→frequency domain mapping, trained from scratch.

  x -> Encoder(x) -> feat -> MappingMLP(feat) -> z -> ResDecoder(z) -> y_hat

- Self-contained model (no AE import)
- Residual blocks in decoder for better gradient flow
- MLP mapping head for domain transformation
- Bilinear upsample + conv (no transposed convolutions)
"""

import argparse
import gzip
import io
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import webdataset as wds

from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    estimate_mean_std,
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
# Encoder (ResNet-18 backbone)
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


class InputEncoder(nn.Module):
    """ResNet-18 backbone: (B,1,280,280) -> (B, feat_dim)"""

    def __init__(self, feat_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(64, 64, 2, 1)
        self.layer2 = self._make_layer(64, 128, 2, 2)
        self.layer3 = self._make_layer(128, 256, 2, 2)
        self.layer4 = self._make_layer(256, 512, 2, 2)

        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, feat_dim)

    def _make_layer(self, in_c, out_c, n, stride):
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
# Mapping MLP (time domain features -> frequency domain latent)
# -------------------------------------------------
class MappingMLP(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=1024, out_dim=1024, num_layers=3):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(dim, hidden_dim), nn.GELU()])
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# -------------------------------------------------
# Residual Decoder (latent -> frequency domain output)
# -------------------------------------------------
class DecoderResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, channels), channels)
        self.act = nn.GELU()

    def forward(self, x):
        identity = x
        x = self.act(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        return self.act(x + identity)


class OutputDecoder(nn.Module):
    """
    Latent vector -> spatial output (B,1,150,218).

    Bilinear upsample + conv at each stage (no transposed convolutions).
    Target sizes: 10x14 -> 19x28 -> 38x55 -> 75x109 -> 150x218
    """

    _sizes = [(19, 28), (38, 55), (75, 109), (150, 218)]

    def __init__(self, latent_dim=1024, bottleneck_ch=64, base_ch=32):
        super().__init__()
        ch1 = base_ch       # 32
        ch2 = base_ch * 2   # 64
        ch3 = base_ch * 4   # 128
        ch4 = base_ch * 8   # 256

        self._h, self._w = 10, 14
        self.bottleneck_ch = bottleneck_ch

        # Latent -> spatial feature map
        self.from_latent = nn.Linear(latent_dim, bottleneck_ch * self._h * self._w)
        self.expand = nn.Sequential(
            nn.Conv2d(bottleneck_ch, ch4, 1, bias=True),
            nn.GroupNorm(8, ch4),
            nn.GELU(),
        )

        # Stage 1: (ch4, 10, 14) -> upsample -> (ch3, 19, 28)
        self.stage1_res = nn.Sequential(DecoderResBlock(ch4), DecoderResBlock(ch4))
        self.stage1_conv = nn.Sequential(
            nn.Conv2d(ch4, ch3, 3, 1, 1, bias=False),
            nn.GroupNorm(8, ch3),
            nn.GELU(),
        )

        # Stage 2: (ch3, 19, 28) -> upsample -> (ch2, 38, 55)
        self.stage2_res = nn.Sequential(DecoderResBlock(ch3), DecoderResBlock(ch3))
        self.stage2_conv = nn.Sequential(
            nn.Conv2d(ch3, ch2, 3, 1, 1, bias=False),
            nn.GroupNorm(8, ch2),
            nn.GELU(),
        )

        # Stage 3: (ch2, 38, 55) -> upsample -> (ch1, 75, 109)
        self.stage3_res = nn.Sequential(DecoderResBlock(ch2), DecoderResBlock(ch2))
        self.stage3_conv = nn.Sequential(
            nn.Conv2d(ch2, ch1, 3, 1, 1, bias=False),
            nn.GroupNorm(8, ch1),
            nn.GELU(),
        )

        # Stage 4: (ch1, 75, 109) -> upsample -> (ch1, 150, 218)
        self.stage4_res = nn.Sequential(DecoderResBlock(ch1), DecoderResBlock(ch1))

        self.out_proj = nn.Conv2d(ch1, 1, 1)

    def forward(self, z):
        x = self.from_latent(z)
        x = x.reshape(-1, self.bottleneck_ch, self._h, self._w)
        x = self.expand(x)

        x = self.stage1_res(x)
        x = F.interpolate(x, size=self._sizes[0], mode="bilinear", align_corners=False)
        x = self.stage1_conv(x)

        x = self.stage2_res(x)
        x = F.interpolate(x, size=self._sizes[1], mode="bilinear", align_corners=False)
        x = self.stage2_conv(x)

        x = self.stage3_res(x)
        x = F.interpolate(x, size=self._sizes[2], mode="bilinear", align_corners=False)
        x = self.stage3_conv(x)

        x = self.stage4_res(x)
        x = F.interpolate(x, size=self._sizes[3], mode="bilinear", align_corners=False)

        return self.out_proj(x)

# -------------------------------------------------
# Full model
# -------------------------------------------------
class InputToOutputNet(nn.Module):
    """
    End-to-end: input (time domain) -> output (frequency domain).

    Encoder (ResNet-18) -> MappingMLP -> Residual Decoder
    """

    def __init__(
        self,
        enc_feat_dim=512,
        map_hidden=1024,
        latent_dim=1024,
        dec_bottleneck_ch=64,
        dec_base_ch=32,
        map_layers=3,
    ):
        super().__init__()
        self.encoder = InputEncoder(feat_dim=enc_feat_dim)
        self.mapping = MappingMLP(
            in_dim=enc_feat_dim,
            hidden_dim=map_hidden,
            out_dim=latent_dim,
            num_layers=map_layers,
        )
        self.decoder = OutputDecoder(
            latent_dim=latent_dim,
            bottleneck_ch=dec_bottleneck_ch,
            base_ch=dec_base_ch,
        )

    def forward(self, x):
        feat = self.encoder(x)
        z = self.mapping(feat)
        return self.decoder(z)

# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--out_dir", required=True)

    # Model - encoder
    ap.add_argument("--enc_feat_dim", type=int, default=512)
    # Model - mapping MLP
    ap.add_argument("--map_hidden", type=int, default=1024)
    ap.add_argument("--map_layers", type=int, default=3)
    # Model - decoder
    ap.add_argument("--latent_dim", type=int, default=1024)
    ap.add_argument("--dec_bottleneck_ch", type=int, default=64)
    ap.add_argument("--dec_base_ch", type=int, default=32)

    # Normalization
    ap.add_argument("--normalize_y", choices=["none", "standard"], default="standard")
    ap.add_argument("--y_stat_batches", type=int, default=200)

    # Training
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    ap.add_argument("--scheduler", choices=["none", "plateau"], default="none")
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from (e.g. last.pt)")

    # Data
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_buffer", type=int, default=5000)
    ap.add_argument("--train_frac", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # Hardware optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = list_shards(args.prepared_wds)
    train_shards, val_shards = split_by_shards(shards, args.seed, args.train_frac)
    print(f"[INFO] train shards: {len(train_shards)}, val shards: {len(val_shards)}")

    # Estimate y normalization stats
    y_mean, y_std = 0.0, 1.0
    if args.normalize_y == "standard":
        print("[INFO] estimating y mean/std from training shards ...")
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
    val_loader = make_input_output_loader(
        val_shards, args.batch_size, val_workers, False, 0,
        normalize_y=args.normalize_y, y_mean=y_mean, y_std=y_std,
    )

    # Model
    model = InputToOutputNet(
        enc_feat_dim=args.enc_feat_dim,
        map_hidden=args.map_hidden,
        latent_dim=args.latent_dim,
        dec_bottleneck_ch=args.dec_bottleneck_ch,
        dec_base_ch=args.dec_base_ch,
        map_layers=args.map_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] model params: {total_params:,}")

    # Compile for faster execution (first step will be slow)
    print("[INFO] Compiling model with torch.compile()...")
    model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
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
    start_epoch = 1

    # Resume from checkpoint
    if args.resume:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            print(f"[INFO] Resuming from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            if "warmup_scheduler" in ckpt:
                warmup_scheduler.load_state_dict(ckpt["warmup_scheduler"])
            if "plateau_scheduler" in ckpt and plateau_scheduler is not None:
                plateau_scheduler.load_state_dict(ckpt["plateau_scheduler"])
            if "best_val" in ckpt:
                best_val = ckpt["best_val"]
            start_epoch = ckpt.get("epoch", 0) + 1
            if "y_mean" in ckpt:
                y_mean = ckpt["y_mean"]
            if "y_std" in ckpt:
                y_std = ckpt["y_std"]
            print(f"[INFO] Resumed at epoch {start_epoch}, best_val={best_val:.6f}")
        else:
            print(f"[WARN] Checkpoint {ckpt_path} not found, training from scratch")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()

        tr_loss = 0.0
        n = 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                y_hat = model(x)
                loss = loss_fn(y_hat, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * x.size(0)
            n += x.size(0)

        tr_loss /= max(n, 1)

        # Validation
        model.eval()
        va_loss = 0.0
        n = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                    y_hat = model(x)
                    loss = loss_fn(y_hat, y)
                va_loss += loss.item() * x.size(0)
                n += x.size(0)

        va_loss /= max(n, 1)

        print(f"Epoch {epoch:03d} train={tr_loss:.6f} val={va_loss:.6f}")

        if epoch <= args.warmup_epochs:
            warmup_scheduler.step()
        elif plateau_scheduler is not None:
            plateau_scheduler.step(va_loss)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "warmup_scheduler": warmup_scheduler.state_dict(),
            "epoch": epoch,
            "best_val": best_val,
            "val_loss": va_loss,
            "y_mean": y_mean,
            "y_std": y_std,
            "args": vars(args),
        }
        if plateau_scheduler is not None:
            ckpt["plateau_scheduler"] = plateau_scheduler.state_dict()

        torch.save(ckpt, out_dir / "last.pt")

        if va_loss < best_val:
            best_val = va_loss
            ckpt["best_val"] = best_val
            torch.save(ckpt, out_dir / "best.pt")

    print(f"[DONE] Best val loss: {best_val:.6f}")

if __name__ == "__main__":
    main()
