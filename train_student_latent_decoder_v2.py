#!/usr/bin/env python3
"""
train_student_latent_decoder_v2.py

End-to-end training:
  x -> student(x) = z_hat -> (optional unnorm) -> ae.decode(z_hat_raw) = y_hat

This v2 focuses on what you want for fine-tuning:
- When decoder is trainable (NOT --freeze_decoder), we do TRUE end-to-end training
  with reconstruction loss as the main / only loss (unless you explicitly enable latent loss).
- Fixes decoder training mode: uses ae.train() when decoder params are trainable, else ae.eval().
- Robust resume:
  - Always restores student weights.
  - Optionally restores optimizer/scaler only if param groups match, otherwise skips with a warning.
- Adds optional LR scheduler:
  - plateau: ReduceLROnPlateau on val loss
  - cosine: CosineAnnealingLR by epoch
  - none: fixed LR

Recommended workflow:
1) Stage-1 (frozen decoder): learn student to produce latents that decode well using fixed decoder
2) Stage-2 (finetune decoder): unfreeze decoder and optimize reconstruction loss end-to-end

Example Stage-1:
  python train_student_latent_decoder_v2.py ... --freeze_decoder --normalize_z --loss_y huber --y_weight 1.0 \
      --lr_scheduler plateau

Example Stage-2 (END-TO-END, recon only):
  python train_student_latent_decoder_v2.py ... --resume /path/to/stage1/best.pt --lr 1e-4 \
      --recon_only --loss_y huber --y_weight 1.0 --lr_scheduler plateau
"""

import argparse
import io
import random
from pathlib import Path
from typing import Optional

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


# ----------------------------
# Loader: (input.npy, output.npy)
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
            x = x[None, ...]
        elif x.ndim != 3:
            raise ValueError(f"Unexpected input.npy shape: {x.shape}")
        t = torch.from_numpy(x).float()
        if clamp_input_0_255:
            t = torch.clamp(t, 0.0, 255.0)
        if normalize_input_01:
            t = t / 255.0
        return t  # (1,H,W)

    def prep_output(y):
        y = decode_npy(y)
        if y.ndim == 2:
            y = y[None, ...]
        elif y.ndim != 3:
            raise ValueError(f"Unexpected output.npy shape: {y.shape}")
        return torch.from_numpy(y).float()  # (1,150,218)

    ds = ds.decode().to_tuple(input_key, output_key).map_tuple(prep_input, prep_output)

    dl_kwargs = dict(
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = 2

    return DataLoader(ds.batched(batch_size, partial=not training), **dl_kwargs)


# ----------------------------
# Student (same as ResNet18LatentRegressor)
# ----------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.act(out + identity)


class ResNet18LatentRegressor(nn.Module):
    def __init__(self, in_ch=1, latent_dim=512, head_hidden=1024, head_dropout=0.1, use_layernorm=False):
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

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
        x = self.maxpool(self.act(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


# ----------------------------
# z stats (optional)
# ----------------------------
@torch.no_grad()
def estimate_z_mean_std(ae, loader, device, mean_y, std_y, normalize_y: str, num_batches=200):
    s1 = None
    s2 = None
    n = 0
    for i, (_, y) in enumerate(loader):
        y = y.to(device)
        if normalize_y == "standard":
            y_in = (y - mean_y) / (std_y + 1e-8)
        else:
            y_in = y
        z = ae.encode(y_in).float()  # raw z
        s1 = z.sum(dim=0) if s1 is None else (s1 + z.sum(dim=0))
        s2 = (z * z).sum(dim=0) if s2 is None else (s2 + (z * z).sum(dim=0))
        n += z.shape[0]
        if i + 1 >= num_batches:
            break
    mean_z = s1 / max(n, 1)
    var_z = s2 / max(n, 1) - mean_z * mean_z
    std_z = torch.sqrt(torch.clamp(var_z, min=1e-12))
    return mean_z, std_z


def norm_z(z_raw, mean_z, std_z):
    if mean_z is None or std_z is None:
        return z_raw
    return (z_raw - mean_z) / (std_z + 1e-8)


def unnorm_z(z_norm, mean_z, std_z):
    if mean_z is None or std_z is None:
        return z_norm
    return z_norm * (std_z + 1e-8) + mean_z


def make_loss(kind: str, huber_delta: float):
    if kind == "mse":
        return nn.MSELoss()
    if kind == "huber":
        return nn.HuberLoss(delta=huber_delta)
    raise ValueError(kind)


def decoder_is_trainable(ae: nn.Module) -> bool:
    return any(p.requires_grad for p in ae.parameters())


def maybe_load_optimizer_state(optimizer, state_dict) -> bool:
    """
    Try to load optimizer state. If param group sizes mismatch, return False.
    """
    if state_dict is None:
        return False
    try:
        optimizer.load_state_dict(state_dict)
        return True
    except ValueError as e:
        msg = str(e).lower()
        if "parameter group" in msg and "doesn't match" in msg:
            return False
        raise


def build_scheduler(optimizer, args):
    """
    Returns a scheduler or None.
    - plateau: ReduceLROnPlateau on val loss
    - cosine: CosineAnnealingLR by epoch
    - none: no scheduler
    """
    if args.lr_scheduler == "none":
        return None

    if args.lr_scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            threshold=args.plateau_threshold,
            min_lr=args.min_lr,
            verbose=True,
        )

    if args.lr_scheduler == "cosine":
        # epoch-based cosine schedule
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
            eta_min=args.min_lr,
        )

    raise ValueError(args.lr_scheduler)


# ----------------------------
# Train / Eval
# ----------------------------
def train_one_epoch(
    student, ae, loader, optimizer, scaler, device,
    mean_y, std_y, normalize_y,
    mean_z, std_z,
    loss_y_fn, y_weight: float,
    latent_loss: bool, loss_z_fn, z_weight: float,
    recon_only: bool,
    log_every=200,
):
    student.train()

    # IMPORTANT: if decoder has trainable params, put AE in train() so dropout etc behave correctly
    if decoder_is_trainable(ae):
        ae.train()
    else:
        ae.eval()

    running = 0.0
    n_samples = 0

    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # y in AE input space
        if normalize_y == "standard":
            y_in = (y - mean_y) / (std_y + 1e-8)
        else:
            y_in = y

        # teacher z (only needed if latent loss enabled)
        if latent_loss and (not recon_only):
            with torch.no_grad():
                z_t_raw = ae.encode(y_in).float()
                z_t = norm_z(z_t_raw, mean_z, std_z)
        else:
            z_t = None

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            z_hat = student(x)              # normalized-z space if mean_z/std_z provided
            z_hat_raw = unnorm_z(z_hat, mean_z, std_z)
            y_hat = ae.decode(z_hat_raw)    # decoded in AE space

            # Reconstruction loss (your main objective)
            loss_y = loss_y_fn(y_hat, y_in)
            loss = loss_y * y_weight

            # Optional latent loss (disabled in recon_only mode)
            loss_z = None
            if latent_loss and (not recon_only):
                loss_z = loss_z_fn(z_hat, z_t)
                loss = loss + z_weight * loss_z

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        running += loss.item() * bs
        n_samples += bs

        if log_every and step % log_every == 0:
            avg = running / max(n_samples, 1)
            if latent_loss and (not recon_only) and loss_z is not None:
                print(
                    f"[TRAIN] step={step} avg={avg:.6f} "
                    f"y={loss_y.item():.6f} z={loss_z.item():.6f}",
                    flush=True
                )
            else:
                print(
                    f"[TRAIN] step={step} avg={avg:.6f} y={loss_y.item():.6f}",
                    flush=True
                )

    return running / max(n_samples, 1)


@torch.no_grad()
def evaluate(
    student, ae, loader, device,
    mean_y, std_y, normalize_y,
    mean_z, std_z,
    loss_y_fn, y_weight: float,
    latent_loss: bool, loss_z_fn, z_weight: float,
    recon_only: bool,
    max_steps=None,
):
    student.eval()
    ae.eval()  # evaluation always eval()

    running = 0.0
    n_samples = 0

    for step, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if normalize_y == "standard":
            y_in = (y - mean_y) / (std_y + 1e-8)
        else:
            y_in = y

        if latent_loss and (not recon_only):
            z_t_raw = ae.encode(y_in).float()
            z_t = norm_z(z_t_raw, mean_z, std_z)
        else:
            z_t = None

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            z_hat = student(x)
            z_hat_raw = unnorm_z(z_hat, mean_z, std_z)
            y_hat = ae.decode(z_hat_raw)

            loss_y = loss_y_fn(y_hat, y_in)
            loss = y_weight * loss_y

            if latent_loss and (not recon_only):
                loss_z = loss_z_fn(z_hat, z_t)
                loss = loss + z_weight * loss_z

        bs = x.size(0)
        running += loss.item() * bs
        n_samples += bs

        if max_steps is not None and step >= max_steps:
            break

    return running / max(n_samples, 1)


def save_checkpoint(path, student, ae, optimizer, scaler, scheduler, epoch, best_val, args, mean_z, std_z):
    ckpt = {
        "epoch": epoch,
        "best_val": best_val,
        "student": student.state_dict(),
        "ae": ae.state_dict(),  # save fine-tuned decoder too
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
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

    ap.add_argument("--input_key", default="input.npy")
    ap.add_argument("--output_key", default="output.npy")

    ap.add_argument("--latent_dim", type=int, default=512)
    ap.add_argument("--head_hidden", type=int, default=1024)
    ap.add_argument("--head_dropout", type=float, default=0.1)
    ap.add_argument("--use_layernorm", action="store_true")

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_buffer", type=int, default=5000)

    # y loss (decoded space)
    ap.add_argument("--loss_y", choices=["mse", "huber"], default="huber")
    ap.add_argument("--y_huber_delta", type=float, default=1.0)
    ap.add_argument("--y_weight", type=float, default=1.0)

    # optional latent loss (teacher alignment)
    ap.add_argument("--latent_loss", action="store_true")
    ap.add_argument("--loss_z", choices=["mse", "huber"], default="huber")
    ap.add_argument("--z_huber_delta", type=float, default=1.0)
    ap.add_argument("--z_weight", type=float, default=0.1)

    # z normalization
    ap.add_argument("--normalize_z", action="store_true")
    ap.add_argument("--z_stat_batches", type=int, default=200)

    # freeze / finetune decoder
    ap.add_argument("--freeze_decoder", action="store_true",
                    help="Freeze AE decoder weights (recommended stage-1).")

    # recon-only mode
    ap.add_argument("--recon_only", action="store_true",
                    help="Use reconstruction loss only (disables latent loss even if --latent_loss is set).")

    # resume
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--resume_optimizer", action="store_true",
                    help="Try to resume optimizer/scaler too. If param-groups mismatch, will skip with warning.")

    # LR scheduler
    ap.add_argument("--lr_scheduler", choices=["none", "plateau", "cosine"], default="plateau")
    ap.add_argument("--min_lr", type=float, default=1e-6)

    # plateau params
    ap.add_argument("--plateau_factor", type=float, default=0.5)
    ap.add_argument("--plateau_patience", type=int, default=6)
    ap.add_argument("--plateau_threshold", type=float, default=1e-4)

    # exclude dirs
    ap.add_argument("--exclude_dirs", nargs="*", default=["twinData0000", "twinData0001", "twinData0002"])

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # ---- Load AE (teacher) ----
    ae_ckpt = torch.load(args.ae_ckpt, map_location=device)
    ae_args = ae_ckpt.get("args", {})
    mean_y = float(ae_ckpt.get("mean", 0.0))
    std_y = float(ae_ckpt.get("std", 1.0))
    normalize_y = ae_args.get("normalize", "standard")

    ae = OutputConvAutoencoder(
        latent_dim=int(ae_args.get("latent_dim", args.latent_dim)),
        base_ch=int(ae_args.get("base_ch", 32)),
        bottleneck_ch=int(ae_args.get("bottleneck_ch", 64)),
        dropout=float(ae_args.get("dropout", 0.0)),
    ).to(device)
    ae.load_state_dict(ae_ckpt["model"], strict=True)

    # Freeze encoder always (student replaces it)
    for p in ae.enc1.parameters(): p.requires_grad_(False)
    for p in ae.enc2.parameters(): p.requires_grad_(False)
    for p in ae.enc3.parameters(): p.requires_grad_(False)
    for p in ae.enc4.parameters(): p.requires_grad_(False)
    for p in ae.pre_latent.parameters(): p.requires_grad_(False)
    for p in ae.to_latent.parameters(): p.requires_grad_(False)

    # Optionally freeze decoder (stage-1)
    if args.freeze_decoder:
        for p in ae.from_latent.parameters(): p.requires_grad_(False)
        for p in ae.post_latent.parameters(): p.requires_grad_(False)
        for p in ae.dec1.parameters(): p.requires_grad_(False)
        for p in ae.dec2.parameters(): p.requires_grad_(False)
        for p in ae.dec3.parameters(): p.requires_grad_(False)
        for p in ae.up4.parameters(): p.requires_grad_(False)
        for p in ae.out_proj.parameters(): p.requires_grad_(False)
        print("[INFO] decoder frozen.")
    else:
        # decoder trainable (stage-2)
        for p in ae.from_latent.parameters(): p.requires_grad_(True)
        for p in ae.post_latent.parameters(): p.requires_grad_(True)
        for p in ae.dec1.parameters(): p.requires_grad_(True)
        for p in ae.dec2.parameters(): p.requires_grad_(True)
        for p in ae.dec3.parameters(): p.requires_grad_(True)
        for p in ae.up4.parameters(): p.requires_grad_(True)
        for p in ae.out_proj.parameters(): p.requires_grad_(True)
        print("[INFO] decoder trainable (fine-tuning enabled).")

    print(f"[INFO] AE normalize_y={normalize_y} mean_y={mean_y:.6f} std_y={std_y:.6f}")

    # ---- shards / split ----
    excluded = set(args.exclude_dirs) if args.exclude_dirs else set()
    all_shards = list_shards(args.prepared_wds, pattern="data-*.tar", exclude_dirs=excluded)
    train_shards, val_shards = split_by_shards(all_shards, seed=args.seed, train_frac=args.train_frac)
    print(f"[INFO] total shards (excluded={sorted(excluded)}): {len(all_shards)}")
    print(f"[INFO] train shards: {len(train_shards)} | val shards: {len(val_shards)}")

    # ---- loaders ----
    train_loader = make_input_output_loader(
        train_shards, args.batch_size, args.num_workers, True, args.shuffle_buffer,
        input_key=args.input_key, output_key=args.output_key,
    )
    val_loader = make_input_output_loader(
        val_shards, args.batch_size, max(1, args.num_workers // 2), False, 0,
        input_key=args.input_key, output_key=args.output_key,
    )

    # ---- student ----
    student = ResNet18LatentRegressor(
        in_ch=1,
        latent_dim=args.latent_dim,
        head_hidden=args.head_hidden,
        head_dropout=args.head_dropout,
        use_layernorm=args.use_layernorm,
    ).to(device)

    # ---- losses ----
    loss_y_fn = make_loss(args.loss_y, args.y_huber_delta)
    loss_z_fn = make_loss(args.loss_z, args.z_huber_delta)

    # ---- z stats (optional) ----
    mean_z = std_z = None
    if args.normalize_z:
        print("[INFO] estimating mean_z/std_z ...")
        # Use AE encoder (frozen) to estimate z stats from train data
        ae.eval()
        mean_z, std_z = estimate_z_mean_std(
            ae=ae, loader=train_loader, device=device,
            mean_y=mean_y, std_y=std_y, normalize_y=normalize_y,
            num_batches=args.z_stat_batches,
        )
        mean_z = mean_z.to(device)
        std_z = std_z.to(device)
        print("[INFO] z stats ready.")

    # ---- optimizer: student always + decoder params only if trainable ----
    params = list(student.parameters())
    decoder_params = [p for p in ae.parameters() if p.requires_grad]
    if decoder_params:
        print(f"[INFO] decoder params trainable: {sum(p.numel() for p in decoder_params):,}")
        params += decoder_params

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    scheduler = build_scheduler(optimizer, args)

    start_epoch = 1
    best_val = float("inf")

    # ---- resume ----
    if args.resume:
        ck = torch.load(args.resume, map_location=device)

        # load student weights
        if "student" in ck:
            student.load_state_dict(ck["student"], strict=True)
        else:
            raise KeyError("Checkpoint missing 'student' key.")

        # restore decoder weights if present (important for resuming stage-2)
        if "ae" in ck:
            try:
                ae.load_state_dict(ck["ae"], strict=True)
                print("[INFO] restored AE state from checkpoint.")
            except Exception:
                print("[WARN] AE state not restored (state mismatch).")

        # optionally load optimizer/scaler/scheduler if requested and compatible
        if args.resume_optimizer:
            ok_opt = maybe_load_optimizer_state(optimizer, ck.get("optimizer", None))
            if not ok_opt:
                print("[WARN] optimizer state not loaded (param groups mismatch). Starting optimizer fresh.")
            else:
                print("[INFO] optimizer state restored.")

            if ck.get("scaler", None) is not None and ok_opt:
                try:
                    scaler.load_state_dict(ck["scaler"])
                    print("[INFO] scaler state restored.")
                except Exception:
                    print("[WARN] scaler state not loaded.")

            if scheduler is not None and ck.get("scheduler", None) is not None and ok_opt:
                try:
                    scheduler.load_state_dict(ck["scheduler"])
                    print("[INFO] scheduler state restored.")
                except Exception:
                    print("[WARN] scheduler state not loaded.")
        else:
            print("[WARN] skipping optimizer/scaler/scheduler state on resume (resume_optimizer not set).")

        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val = float(ck.get("best_val", best_val))
        print(f"[INFO] resumed at epoch={start_epoch} best_val={best_val:.6f}")

    # If recon_only enabled, force-disable latent loss
    latent_loss = bool(args.latent_loss) and (not args.recon_only)
    if args.recon_only and args.latent_loss:
        print("[INFO] --recon_only enabled: latent loss will be disabled.")

    # ---- loop ----
    for epoch in range(start_epoch, args.epochs + 1):
        tr = train_one_epoch(
            student, ae, train_loader, optimizer, scaler, device,
            mean_y, std_y, normalize_y,
            mean_z, std_z,
            loss_y_fn, args.y_weight,
            latent_loss, loss_z_fn, args.z_weight,
            recon_only=args.recon_only,
        )
        va = evaluate(
            student, ae, val_loader, device,
            mean_y, std_y, normalize_y,
            mean_z, std_z,
            loss_y_fn, args.y_weight,
            latent_loss, loss_z_fn, args.z_weight,
            recon_only=args.recon_only,
        )

        # step scheduler
        if scheduler is not None:
            if args.lr_scheduler == "plateau":
                scheduler.step(va)
            else:
                scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        extra = " recon_only" if args.recon_only else ""
        print(
            f"Epoch {epoch:03d}/{args.epochs} train={tr:.6f} val={va:.6f} lr={lr_now:.2e}{extra}",
            flush=True
        )

        save_checkpoint(out_dir / "last.pt", student, ae, optimizer, scaler, scheduler, epoch, best_val, args, mean_z, std_z)
        if va < best_val:
            best_val = va
            save_checkpoint(out_dir / "best.pt", student, ae, optimizer, scaler, scheduler, epoch, best_val, args, mean_z, std_z)
            print(f"[INFO] new best: {best_val:.6f}", flush=True)

    print("[DONE] training complete.")
    print(f"Best val loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
