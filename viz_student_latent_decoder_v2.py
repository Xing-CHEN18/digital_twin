#!/usr/bin/env python3
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    OutputConvAutoencoder,
)
from train_input_to_latent import make_input_output_loader
from train_student_latent_decoder_v2 import ResNet18LatentRegressor  # or wherever your student class lives


def cosine_sim(a, b, eps=1e-8):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def normalize_01(a, vmin=None, vmax=None, eps=1e-8):
    if vmin is None:
        vmin = float(np.min(a))
    if vmax is None:
        vmax = float(np.max(a))
    return (a - vmin) / (vmax - vmin + eps)


def y_to_ae_space(y, normalize_y: str, mean_y: float, std_y: float):
    if normalize_y == "standard":
        return (y - mean_y) / (std_y + 1e-8)
    return y


def ae_space_to_y(y_ae, normalize_y: str, mean_y: float, std_y: float):
    if normalize_y == "standard":
        return y_ae * std_y + mean_y
    return y_ae


def unnorm_z(z_norm, mean_z, std_z):
    if mean_z is None or std_z is None:
        return z_norm
    return z_norm * (std_z + 1e-8) + mean_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--ae_ckpt", required=True, help="Teacher AE checkpoint (fallback decoder)")
    ap.add_argument("--student_ckpt", required=True, help="Checkpoint from train_student_latent_decoder(_v2).py")
    ap.add_argument("--out_png", default="./outputs/student_latent_decoder_val.png")
    ap.add_argument("--n_examples", type=int, default=16)
    ap.add_argument("--latent_plot_dims", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--input_key", default="input.npy")
    ap.add_argument("--output_key", default="output.npy")
    ap.add_argument("--exclude_dirs", nargs="*", default=None)
    args = ap.parse_args()

    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # -----------------------------
    # Load teacher AE (for encoder + fallback decoder)
    # -----------------------------
    ae_ckpt = torch.load(args.ae_ckpt, map_location=device)
    ae_args = ae_ckpt.get("args", {})
    mean_y = float(ae_ckpt.get("mean", 0.0))
    std_y = float(ae_ckpt.get("std", 1.0))
    normalize_y = ae_args.get("normalize", "standard")

    ae = OutputConvAutoencoder(
        latent_dim=int(ae_args.get("latent_dim", 512)),
        base_ch=int(ae_args.get("base_ch", 32)),
        bottleneck_ch=int(ae_args.get("bottleneck_ch", 64)),
        dropout=float(ae_args.get("dropout", 0.0)),
    ).to(device)
    ae.load_state_dict(ae_ckpt["model"], strict=True)
    ae.eval()

    # -----------------------------
    # Load student_latent_decoder checkpoint
    # -----------------------------
    ck = torch.load(args.student_ckpt, map_location=device)
    sargs = ck.get("args", {})

    student = ResNet18LatentRegressor(
        in_ch=1,
        latent_dim=int(sargs.get("latent_dim", 512)),
        head_hidden=int(sargs.get("head_hidden", 1024)),
        head_dropout=float(sargs.get("head_dropout", 0.1)),
        use_layernorm=bool(sargs.get("use_layernorm", False)),
    ).to(device)

    if "student" not in ck:
        raise KeyError("Expected ckpt['student'] in checkpoint (from train_student_latent_decoder.py).")
    student.load_state_dict(ck["student"], strict=True)
    student.eval()

    # z stats if used
    mean_z = ck.get("mean_z", None)
    std_z = ck.get("std_z", None)
    if mean_z is not None and std_z is not None:
        mean_z = mean_z.to(device).float()
        std_z = std_z.to(device).float()
        print("[INFO] checkpoint has mean_z/std_z (student outputs normalized z).")
    else:
        mean_z = std_z = None
        print("[INFO] checkpoint has no mean_z/std_z (student outputs raw z).")

    # If checkpoint saved AE weights (fine-tuned decoder), load them
    if isinstance(ck.get("ae", None), dict):
        ae.load_state_dict(ck["ae"], strict=True)
        ae.eval()
        print("[INFO] Loaded fine-tuned AE/decoder from ckpt['ae']. (true end-to-end viz)")
    else:
        print("[WARN] ckpt has no 'ae' weights. Using decoder from --ae_ckpt (fallback).")

    # -----------------------------
    # Recreate val shards (match training)
    # -----------------------------
    train_frac = float(sargs.get("train_frac", 0.9))
    split_seed = int(sargs.get("seed", args.seed))

    exclude_dirs = None
    if args.exclude_dirs is not None:
        exclude_dirs = set(args.exclude_dirs)
    else:
        ex = sargs.get("exclude_dirs", None)
        if isinstance(ex, (list, tuple)):
            exclude_dirs = set(ex)

    if exclude_dirs:
        all_shards = list_shards(args.prepared_wds, pattern="data-*.tar", exclude_dirs=exclude_dirs)
        print(f"[INFO] excluding dirs: {sorted(exclude_dirs)}")
    else:
        all_shards = list_shards(args.prepared_wds, pattern="data-*.tar")

    _, val_shards = split_by_shards(all_shards, seed=split_seed, train_frac=train_frac)

    loader = make_input_output_loader(
        val_shards,
        batch_size=1,
        num_workers=args.num_workers,
        training=False,
        shuffle_buffer=2000 if args.shuffle else 0,
        input_key=args.input_key,
        output_key=args.output_key,
        clamp_input_0_255=True,
        normalize_input_01=True,
    )

    # -----------------------------
    # Collect examples
    # -----------------------------
    examples = []
    it = iter(loader)

    for _ in range(args.n_examples):
        try:
            x, y = next(it)
        except StopIteration:
            break

        x = x.to(device)
        y = y.to(device)

        y_in = y_to_ae_space(y, normalize_y, mean_y, std_y)

        with torch.no_grad():
            z_t_raw = ae.encode(y_in).float()     # teacher latent (raw)
            z_hat = student(x).float()            # student latent (maybe normalized)
            z_hat_raw = unnorm_z(z_hat, mean_z, std_z)
            y_hat_in = ae.decode(z_hat_raw).float()

        # back to original y scale for viz
        y_den = ae_space_to_y(y_in, normalize_y, mean_y, std_y)
        yhat_den = ae_space_to_y(y_hat_in, normalize_y, mean_y, std_y)

        x_np = x[0, 0].cpu().numpy()
        y_np = y_den[0, 0].cpu().numpy()
        yh_np = yhat_den[0, 0].cpu().numpy()

        vmin = float(min(y_np.min(), yh_np.min()))
        vmax = float(max(y_np.max(), yh_np.max()))
        y01 = normalize_01(y_np, vmin=vmin, vmax=vmax)
        yh01 = normalize_01(yh_np, vmin=vmin, vmax=vmax)
        err01 = yh01 - y01

        zt_np = z_t_raw[0].cpu().numpy()
        zh_np = z_hat_raw[0].cpu().numpy()
        mse_z = float(np.mean((zh_np - zt_np) ** 2))
        cos_z = cosine_sim(zh_np, zt_np)

        examples.append((x_np, y01, yh01, err01, zt_np, zh_np, mse_z, cos_z))

    if not examples:
        raise RuntimeError("No examples loaded. Check shards/keys.")

    max_abs_err = max(float(np.max(np.abs(e[3]))) for e in examples)
    max_abs_err = max(max_abs_err, 1e-6)
    K = max(1, min(args.latent_plot_dims, examples[0][4].shape[0]))

    # -----------------------------
    # Plot
    # -----------------------------
    nrows = len(examples)
    fig, axes = plt.subplots(nrows=nrows, ncols=5, figsize=(22, 3.2 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (x_np, y01, yh01, err01, zt_np, zh_np, mse_z, cos_z) in enumerate(examples):
        ax = axes[r, 0]
        im = ax.imshow(x_np, cmap="gray")
        ax.set_title("Input x (0..1)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        ax = axes[r, 1]
        im = ax.imshow(y01, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title("Target y (0..1)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        ax = axes[r, 2]
        im = ax.imshow(yh01, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_title("Pred y_hat (0..1)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        ax = axes[r, 3]
        im = ax.imshow(err01, aspect="auto", cmap="bwr", vmin=-max_abs_err, vmax=max_abs_err)
        ax.set_title("Error (norm01)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        ax = axes[r, 4]
        xs = np.arange(K)
        ax.plot(xs, zt_np[:K], label="z_target", linewidth=1.0)
        ax.plot(xs, zh_np[:K], label="z_pred", linewidth=1.0)
        ax.set_title(f"Latent (first {K})\nMSE={mse_z:.4f}  cos={cos_z:.4f}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    plt.close(fig)

    print(f"[DONE] saved to: {args.out_png}")
    print(f"[INFO] rows={nrows}, max|err(norm01)|={max_abs_err:.6f}")


if __name__ == "__main__":
    main()
