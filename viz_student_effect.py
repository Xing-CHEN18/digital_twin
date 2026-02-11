#!/usr/bin/env python3
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# Import AE utilities/model
from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    OutputConvAutoencoder,
)

# Import student model + loader from training script
from train_input_to_latent import (
    ResNet18LatentRegressor,
    make_input_output_loader,
)


def cosine_sim(a, b, eps=1e-8):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def normalize_01(a, vmin=None, vmax=None, eps=1e-8):
    """Normalize numpy array to [0,1] given vmin/vmax (defaults from a)."""
    if vmin is None:
        vmin = float(np.min(a))
    if vmax is None:
        vmax = float(np.max(a))
    return (a - vmin) / (vmax - vmin + eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--ae_ckpt", required=True)
    ap.add_argument("--student_ckpt", required=True)
    ap.add_argument("--out_png", default="./outputs/student_effect_norm01.png")
    ap.add_argument("--n_examples", type=int, default=8)
    ap.add_argument("--latent_plot_dims", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--input_key", default="input.npy")
    ap.add_argument("--output_key", default="output.npy")
    args = ap.parse_args()

    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    # -----------------------------
    # Load AE checkpoint (teacher)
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
    for p in ae.parameters():
        p.requires_grad_(False)

    # -----------------------------
    # Load student checkpoint
    # -----------------------------
    stu_ckpt = torch.load(args.student_ckpt, map_location=device)
    sargs = stu_ckpt.get("args", {})

    student = ResNet18LatentRegressor(
        in_ch=1,
        latent_dim=int(sargs.get("latent_dim", 512)),
        head_hidden=int(sargs.get("head_hidden", 1024)),
        head_dropout=float(sargs.get("head_dropout", 0.1)),
        use_layernorm=bool(sargs.get("use_layernorm", False)),
    ).to(device)
    student.load_state_dict(stu_ckpt["model"], strict=True)
    student.eval()

    # If training used z-normalization, these exist
    mean_z = stu_ckpt.get("mean_z", None)
    std_z = stu_ckpt.get("std_z", None)
    if mean_z is not None and std_z is not None:
        mean_z = mean_z.to(device).float()
        std_z = std_z.to(device).float()
        z_was_normalized = True
        print("[INFO] student ckpt has mean_z/std_z (z-normalized training).")
    else:
        z_was_normalized = False
        print("[INFO] student ckpt has no mean_z/std_z (no z-normalization).")

    # -----------------------------
    # Recreate val shards same as training
    # -----------------------------
    train_frac = float(sargs.get("train_frac", 0.9))
    split_seed = int(sargs.get("seed", args.seed))
    all_shards = list_shards(args.prepared_wds, pattern="data-*.tar")
    _, val_shards = split_by_shards(all_shards, seed=split_seed, train_frac=train_frac)

    # Loader (y is raw float; AE normalization applied below)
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
            x, y = next(it)  # x:(1,1,280,280), y:(1,1,150,218)
        except StopIteration:
            break

        x = x.to(device)
        y = y.to(device)

        # Target latent from AE encoder (AE expects normalized y if it was trained that way)
        if normalize_y == "standard":
            y_in = (y - mean_y) / (std_y + 1e-8)
        else:
            y_in = y

        with torch.no_grad():
            z_t = ae.encode(y_in).float()      # true latent
            z_hat = student(x).float()         # predicted latent (maybe normalized)

            # Undo z normalization if needed before decoding
            if z_was_normalized:
                z_hat_decode = z_hat * (std_z + 1e-8) + mean_z
                z_hat_metric = z_hat_decode
            else:
                z_hat_decode = z_hat
                z_hat_metric = z_hat

            y_hat_norm = ae.decode(z_hat_decode)  # AE output is in AE's y-space (normalized if trained that way)

        # ---- Convert BOTH target and prediction to ORIGINAL y scale (for consistent vmin/vmax), then map to [0,1]
        if normalize_y == "standard":
            y_den = y_in * std_y + mean_y
            yhat_den = y_hat_norm * std_y + mean_y
        else:
            y_den = y
            yhat_den = y_hat_norm

        x_np = x[0, 0].cpu().numpy()
        y_np = y_den[0, 0].cpu().numpy()
        yh_np = yhat_den[0, 0].cpu().numpy()

        # Per-example shared range, then normalize to [0,1]
        vmin = float(min(y_np.min(), yh_np.min()))
        vmax = float(max(y_np.max(), yh_np.max()))
        y_norm01 = normalize_01(y_np, vmin=vmin, vmax=vmax)
        yh_norm01 = normalize_01(yh_np, vmin=vmin, vmax=vmax)
        err_norm01 = yh_norm01 - y_norm01

        zt_np = z_t[0].cpu().numpy()
        zh_np = z_hat_metric[0].cpu().numpy()
        mse_z = float(np.mean((zh_np - zt_np) ** 2))
        cos_z = cosine_sim(zh_np, zt_np)

        examples.append((x_np, y_norm01, yh_norm01, err_norm01, zt_np, zh_np, mse_z, cos_z))

    if not examples:
        raise RuntimeError("No examples loaded. Check keys/shards.")

    # Consistent error range across rows
    max_abs_err = max(float(np.max(np.abs(e[3]))) for e in examples)
    max_abs_err = max(max_abs_err, 1e-6)

    K = max(1, min(args.latent_plot_dims, examples[0][4].shape[0]))

    # -----------------------------
    # Plot grid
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
