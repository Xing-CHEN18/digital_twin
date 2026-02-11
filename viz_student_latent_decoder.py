#!/usr/bin/env python3
import argparse
import io
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# AE utilities/model
from train_output_autoencoder import (
    list_shards,
    split_by_shards,
    OutputConvAutoencoder,
)

# Loader (input, output)
from train_input_to_latent import make_input_output_loader

# Student regressor (input->latent)
from train_input_to_latent import ResNet18LatentRegressor


def cosine_sim(a, b, eps=1e-8):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def normalize_01(a, vmin=None, vmax=None, eps=1e-8):
    if vmin is None:
        vmin = float(np.min(a))
    if vmax is None:
        vmax = float(np.max(a))
    return (a - vmin) / (vmax - vmin + eps)


def _y_to_ae_space(y, normalize_y: str, mean_y: float, std_y: float):
    if normalize_y == "standard":
        return (y - mean_y) / (std_y + 1e-8)
    return y


def _ae_space_to_y(y_ae, normalize_y: str, mean_y: float, std_y: float):
    if normalize_y == "standard":
        return y_ae * std_y + mean_y
    return y_ae


def _unnorm_z(z_norm, mean_z, std_z):
    if mean_z is None or std_z is None:
        return z_norm
    return z_norm * (std_z + 1e-8) + mean_z


def _try_load_decoder_from_student_ckpt(ae: OutputConvAutoencoder, stu_state: dict) -> bool:
    """
    Try to load decoder weights from student checkpoint into AE model.
    Supports a few common checkpoint layouts:
      - ckpt["decoder"] : state_dict for decoder modules only or full AE
      - ckpt["ae"]      : state_dict for full AE (including decoder)
      - ckpt["model"]   : if it's a combined model state_dict with keys like 'decoder.xxx' or 'ae.xxx'

    Returns True if something decoder-like was loaded, else False.
    """
    loaded_any = False

    # Case A: explicit decoder field
    if isinstance(stu_state.get("decoder", None), dict):
        dec_sd = stu_state["decoder"]
        missing, unexpected = ae.load_state_dict(dec_sd, strict=False)
        loaded_any = True
        print(f"[INFO] loaded decoder from ckpt['decoder'] (strict=False). "
              f"missing={len(missing)} unexpected={len(unexpected)}")

    # Case B: explicit AE field
    elif isinstance(stu_state.get("ae", None), dict):
        ae_sd = stu_state["ae"]
        missing, unexpected = ae.load_state_dict(ae_sd, strict=False)
        loaded_any = True
        print(f"[INFO] loaded AE/decoder from ckpt['ae'] (strict=False). "
              f"missing={len(missing)} unexpected={len(unexpected)}")

    # Case C: combined model in ckpt["model"] with namespacing
    else:
        model_sd = stu_state.get("model", None)
        if isinstance(model_sd, dict):
            # Pull keys that look like they belong to a decoder
            # Update this list if your combined model uses different prefixes.
            prefixes = ("decoder.", "ae.", "ae_model.", "teacher.", "net.")
            candidate = {}

            for k, v in model_sd.items():
                for pref in prefixes:
                    if k.startswith(pref):
                        # strip prefix and keep only keys that exist in AE
                        k2 = k[len(pref):]
                        if k2 in ae.state_dict():
                            candidate[k2] = v
                        break

            if candidate:
                missing, unexpected = ae.load_state_dict(candidate, strict=False)
                loaded_any = True
                print(f"[INFO] loaded decoder-like weights from ckpt['model'] via prefix stripping. "
                      f"keys={len(candidate)} missing={len(missing)} unexpected={len(unexpected)}")

    return loaded_any


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared_wds", required=True)
    ap.add_argument("--ae_ckpt", required=True, help="Teacher AE checkpoint (for encoder + fallback decoder)")
    ap.add_argument("--student_ckpt", required=True, help="Student (or student+decoder) checkpoint")
    ap.add_argument("--out_png", default="./outputs/student_effect_val.png")
    ap.add_argument("--n_examples", type=int, default=16)
    ap.add_argument("--latent_plot_dims", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--input_key", default="input.npy")
    ap.add_argument("--output_key", default="output.npy")

    # Optional: if you excluded dirs during training, pass them here too (so the split matches)
    ap.add_argument("--exclude_dirs", nargs="*", default=None,
                    help="Folder names to exclude when listing shards (must match training). "
                         "Example: --exclude_dirs twinData0000 twinData0001 twinData0002")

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

    print(f"[INFO] loaded teacher AE. normalize_y={normalize_y} mean_y={mean_y:.6f} std_y={std_y:.6f}")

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

    # Typical field name is ckpt["model"] for student-only.
    # If your train_student_latent_decoder.py stored student weights under "student", this also works.
    if isinstance(stu_ckpt.get("student", None), dict):
        student.load_state_dict(stu_ckpt["student"], strict=True)
        print("[INFO] loaded student from ckpt['student']")
    else:
        student.load_state_dict(stu_ckpt["model"], strict=True)
        print("[INFO] loaded student from ckpt['model']")

    student.eval()

    # z-normalization stats if present
    mean_z = stu_ckpt.get("mean_z", None)
    std_z = stu_ckpt.get("std_z", None)
    z_was_normalized = (mean_z is not None and std_z is not None)
    if z_was_normalized:
        mean_z = mean_z.to(device).float()
        std_z = std_z.to(device).float()
        print("[INFO] student ckpt has mean_z/std_z (z-normalized outputs).")
    else:
        mean_z = std_z = None
        print("[INFO] student ckpt has no mean_z/std_z (raw z outputs).")

    # -----------------------------
    # If the student training included a fine-tuned decoder, load it
    # -----------------------------
    decoder_loaded = _try_load_decoder_from_student_ckpt(ae, stu_ckpt)
    if decoder_loaded:
        print("[INFO] using decoder weights from student checkpoint.")
    else:
        print("[INFO] using decoder weights from AE checkpoint (fallback).")

    # -----------------------------
    # Recreate val shards same as training
    # -----------------------------
    train_frac = float(sargs.get("train_frac", 0.9))
    split_seed = int(sargs.get("seed", args.seed))

    # Exclusions must match training if you used them.
    exclude_dirs = None
    if args.exclude_dirs is not None:
        exclude_dirs = set(args.exclude_dirs)
    else:
        # If training args stored exclude dirs, honor them
        ex_from_ckpt = sargs.get("exclude_dirs", None)
        if isinstance(ex_from_ckpt, (list, tuple)):
            exclude_dirs = set(ex_from_ckpt)

    if exclude_dirs:
        all_shards = list_shards(args.prepared_wds, pattern="data-*.tar", exclude_dirs=exclude_dirs)
        print(f"[INFO] excluding dirs: {sorted(exclude_dirs)}")
    else:
        all_shards = list_shards(args.prepared_wds, pattern="data-*.tar")

    _, val_shards = split_by_shards(all_shards, seed=split_seed, train_frac=train_frac)

    # Loader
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

        y_in = _y_to_ae_space(y, normalize_y=normalize_y, mean_y=mean_y, std_y=std_y)

        with torch.no_grad():
            z_t = ae.encode(y_in).float()          # teacher latent (raw)
            z_hat = student(x).float()             # student latent (maybe normalized)

            # If student outputs normalized z, unnormalize before decoding
            z_hat_raw = _unnorm_z(z_hat, mean_z, std_z)
            y_hat_in = ae.decode(z_hat_raw).float()  # predicted in AE-space (normalized if AE trained with standard)

        # Convert y and y_hat back to original scale for visualization
        y_den = _ae_space_to_y(y_in, normalize_y, mean_y, std_y)
        yhat_den = _ae_space_to_y(y_hat_in, normalize_y, mean_y, std_y)

        x_np = x[0, 0].cpu().numpy()
        y_np = y_den[0, 0].cpu().numpy()
        yh_np = yhat_den[0, 0].cpu().numpy()

        # normalize to [0,1] per-example using shared vmin/vmax
        vmin = float(min(y_np.min(), yh_np.min()))
        vmax = float(max(y_np.max(), yh_np.max()))
        y01 = normalize_01(y_np, vmin=vmin, vmax=vmax)
        yh01 = normalize_01(yh_np, vmin=vmin, vmax=vmax)
        err01 = yh01 - y01

        # Latent metrics always computed in RAW latent space
        zt_np = z_t[0].cpu().numpy()
        zh_np = z_hat_raw[0].cpu().numpy()
        mse_z = float(np.mean((zh_np - zt_np) ** 2))
        cos_z = cosine_sim(zh_np, zt_np)

        examples.append((x_np, y01, yh01, err01, zt_np, zh_np, mse_z, cos_z))

    if not examples:
        raise RuntimeError("No examples loaded. Check keys/shards.")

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
