import argparse
import io
from pathlib import Path

import numpy as np
import scipy.ndimage
import datasets as ds


def npy_bytes(arr):
    """Save numpy array to .npy bytes. ShardWriter handles gzip for .gz keys."""
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def smooth_background(bg: np.ndarray, bg_step: int) -> np.ndarray:
    K = np.ones((bg_step, bg_step), dtype=np.float32) / (bg_step * bg_step)
    return scipy.ndimage.convolve(bg.astype(np.float32), K, mode="nearest")


def find_pairs(folder: Path):
    """Return list of (data_ds_path, meta_ds_path) pairs in this folder."""
    meta_files = sorted(folder.glob("*_meta.ds"))
    pairs = []
    for m in meta_files:
        data_file = Path(str(m).replace("_meta.ds", ".ds"))
        if data_file.exists():
            pairs.append((data_file, m))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", required=True, help=".../20260123/ds")
    ap.add_argument("--out_root", required=True, help=".../20260123/prepared_wds")
    ap.add_argument("--exclude", default="", help="comma-separated folder names to skip")
    ap.add_argument("--only_folders", default="", help="comma-separated folder names to process only")
    ap.add_argument("--bg_step", type=int, default=10)
    ap.add_argument("--samples_per_shard", type=int, default=2000)
    ap.add_argument("--min_time_taken", type=float, default=100.0)
    args = ap.parse_args()

    import webdataset as wds

    src_root = Path(args.src_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    exclude = set([x.strip() for x in args.exclude.split(",") if x.strip()])
    only = set([x.strip() for x in args.only_folders.split(",") if x.strip()])

    folders = sorted([p for p in src_root.iterdir() if p.is_dir()])
    if only:
        folders = [p for p in folders if p.name in only]

    total_samples = 0
    skipped_pairs = 0

    for f in folders:
        if f.name in exclude:
            print(f"[SKIP] excluded folder: {f.name}")
            continue

        pairs = find_pairs(f)
        if not pairs:
            print(f"[WARN] no (*_meta.ds, *.ds) pairs found in {f}")
            continue

        # One continuous shard stream per folder
        out_dir = out_root / f.name
        out_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(out_dir / "data-%06d.tar")
        sink = wds.ShardWriter(pattern, maxcount=args.samples_per_shard)

        print(f"[INFO] folder: {f.name}  pairs={len(pairs)}  -> writing shards to {out_dir}")

        local_idx = 0  # unique keys within folder stream

        for data_path, meta_path in pairs:
            meta = ds.load(str(meta_path))

            # filter: time_taken
            if "time_taken" not in meta.keys():
                print(f"  [SKIP] {meta_path.name}: missing 'time_taken'")
                skipped_pairs += 1
                continue

            time_taken = float(meta["time_taken"])
            if time_taken < args.min_time_taken:
                print(f"  [SKIP] {meta_path.name}: time_taken={time_taken:.3f} < {args.min_time_taken}")
                skipped_pairs += 1
                continue

            if "background" not in meta.keys():
                print(f"  [SKIP] {meta_path.name}: missing 'background'")
                skipped_pairs += 1
                continue

            bg = smooth_background(np.asarray(meta["background"]), args.bg_step)  # (150,218)

            data = ds.load(str(data_path))
            x = np.asarray(data.label)                      # (N,280,280) uint8
            y_raw = np.asarray(data.raw).astype(np.float32) # (N,150,218)
            y = y_raw - bg[None, :, :]

            # write all samples from this .ds into the folder stream
            n = x.shape[0]
            for i in range(n):
                sink.write({
                    "__key__": f"{f.name}-{local_idx:09d}",
                    "input.npy.gz": npy_bytes(x[i].astype(np.uint8)),
                    "output.npy.gz": npy_bytes(y[i].astype(np.float16)),
                })
                local_idx += 1

            total_samples += n
            print(f"  [OK] {data_path.name}: wrote {n} samples  time_taken={time_taken:.3f}")

        sink.close()
        print(f"[DONE] folder {f.name}: wrote {local_idx} samples total")

    print("\n[ALL DONE]")
    print(f"total samples written: {total_samples}")
    print(f"skipped pairs: {skipped_pairs}")
    print(f"output root: {out_root}")


if __name__ == "__main__":
    main()
