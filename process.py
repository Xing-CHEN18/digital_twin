import datasets as ds


import numpy as np

def summarize_value(v, max_items=8):
    """Return (shape, dtype, preview_string) for scalars / arrays."""
    if isinstance(v, np.ndarray):
        shape = v.shape
        dtype = str(v.dtype)
        flat = v.ravel()
        n = min(flat.size, max_items)
        preview = np.array2string(flat[:n], separator=", ")
        if flat.size > n:
            preview = preview[:-1] + ", ...]"
        return shape, dtype, preview

    # dataset-like objects (your custom class) if they ever appear
    if hasattr(v, "raw") and hasattr(v, "axes"):
        shape = v.raw.shape
        dtype = str(v.raw.dtype)
        preview = f"axes={v.axes}"
        return shape, dtype, preview

    # scalars / strings
    try:
        # numpy scalar?
        if isinstance(v, np.generic):
            return (), str(v.dtype), str(v)
    except Exception:
        pass

    return (), type(v).__name__, (repr(v)[:120] + ("..." if len(repr(v)) > 120 else ""))


def inspect_datadict_summary(dd):
    print(dd)
    print("=" * 100)
    print(f"{'NAME':35} {'TYPE':18} {'SHAPE':18} {'DTYPE':10} PREVIEW")
    print("-" * 100)

    for key in dd.keys():
        v = dd[key]
        shape, dtype, preview = summarize_value(v)
        tname = type(v).__name__
        print(f"{key:35} {tname:18} {str(shape):18} {dtype:10} {preview}")



import numpy as np

def _preview(v, max_items=8, max_len=120):
    if isinstance(v, np.ndarray):
        flat = v.ravel()
        n = min(flat.size, max_items)
        s = np.array2string(flat[:n], separator=", ")
        if flat.size > n:
            s = s[:-1] + ", ...]"
        return s
    r = repr(v)
    return r[:max_len] + ("..." if len(r) > max_len else "")

def inspect_dataset_summary(ds, axis_preview_items=6):
    print(ds)
    print("=" * 110)

    # ---------- RAW ----------
    raw = ds.raw
    print("RAW")
    print(f"  type:   {type(raw).__name__}")
    print(f"  shape:  {raw.shape}")
    print(f"  dtype:  {raw.dtype}")
    print(f"  min:    {raw.min()}")
    print(f"  max:    {raw.max()}")
    print(f"  preview:{_preview(raw, max_items=axis_preview_items)}")
    print("-" * 110)

    # ---------- AXES ----------
    print(f"{'AXIS':15} {'TYPE':18} {'SHAPE':20} {'DTYPE':10} MIN    MAX    PREVIEW")
    print("-" * 110)

    for ax in ds.axes:
        v = getattr(ds, ax)

        if isinstance(v, np.ndarray):
            tname = "ndarray"
            shape = v.shape
            dtype = str(v.dtype)

            # only compute min/max for numeric arrays
            if np.issubdtype(v.dtype, np.number):
                vmin = v.min()
                vmax = v.max()
            else:
                vmin = vmax = "-"

        else:
            tname = type(v).__name__
            shape = ()
            dtype = tname
            vmin = vmax = "-"

        print(
            f"{ax:15} {tname:18} {str(shape):20} {dtype:10} "
            f"{str(vmin):6} {str(vmax):6} {_preview(v, max_items=axis_preview_items)}"
        )

    print("-" * 110)

    # ---------- METADATA ----------
    print("METADATA")
    if not getattr(ds, "metadata", None):
        print("  (empty)")
    else:
        for k, v in ds.metadata.items():
            if isinstance(v, np.ndarray):
                print(
                    f"  {k}: ndarray shape={v.shape}, dtype={v.dtype}, "
                    f"min={v.min()}, max={v.max()}, preview={_preview(v)}"
                )
            else:
                print(f"  {k}: {type(v).__name__} value={_preview(v)}")

    print("-" * 110)

    # ---------- CUTS ----------
    print("CUTS")
    if not getattr(ds, "cut", None):
        print("  (empty)")
    else:
        for k, v in ds.cut.items():
            if isinstance(v, np.ndarray):
                print(
                    f"  {k}: ndarray shape={v.shape}, dtype={v.dtype}, "
                    f"min={v.min()}, max={v.max()}, preview={_preview(v)}"
                )
            else:
                print(f"  {k}: {type(v).__name__} value={_preview(v)}")

    print("=" * 110)


import matplotlib.pyplot as plt
import os

def show_sample(
    data,
    idx=0,
    spectrum_reduce="sum",
    log_raw=False,
    save_path=None,      # NEW
    dpi=150              # NEW
):
    """
    Visualize one sample and optionally save the figure.

    Parameters
    ----------
    save_path : str or None
        If provided, saves the figure to this path (e.g. 'sample_000.png')
    dpi : int
        Resolution for saved image
    """

    N = data.raw.shape[0]
    if not (0 <= idx < N):
        raise IndexError(f"idx must be in [0, {N-1}], got {idx}")

    label = data.label[idx]
    raw2d = data.raw[idx]

    y_vals = getattr(data, "y", np.arange(raw2d.shape[0]))
    wl_vals = getattr(data, "wl", np.arange(raw2d.shape[1]))

    if log_raw:
        raw2d_plot = np.log1p(raw2d.astype(np.float64))
    else:
        raw2d_plot = raw2d

    do_spectrum = spectrum_reduce in ("sum", "mean")
    ncols = 3 if do_spectrum else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5*ncols, 5))

    # ---- label ----
    im0 = axes[0].imshow(label, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Label idx={idx}")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # ---- raw heatmap ----
    extent = [wl_vals[0], wl_vals[-1], y_vals[-1], y_vals[0]]
    im1 = axes[1].imshow(raw2d_plot, aspect="auto", extent=extent)
    axes[1].set_title("Raw (y × wl)" + (" [log]" if log_raw else ""))
    axes[1].set_xlabel("wl")
    axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # ---- spectrum ----
    if do_spectrum:
        raw_float = raw2d.astype(np.float64)
        spec = raw_float.sum(axis=0) if spectrum_reduce == "sum" else raw_float.mean(axis=0)
        if log_raw:
            spec = np.log1p(spec)

        axes[2].plot(wl_vals, spec)
        axes[2].set_title(f"Spectrum ({spectrum_reduce})")
        axes[2].set_xlabel("wl")
        axes[2].set_ylabel(spectrum_reduce)

    plt.tight_layout()

    # ---------- SAVE (NEW) ----------
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved image to: {save_path}")

    plt.show()


def plot_full_power_spectrum(dd, log_scale=False, save_path=None):
    fps = dd["full_power_spectrum"]
    fps = np.asarray(fps)

    # optional log to improve contrast
    img = np.log1p(fps.astype(np.float32)) if log_scale else fps

    plt.figure(figsize=(10, 5))
    plt.imshow(img, aspect="auto")
    plt.title("full_power_spectrum" + (" (log1p)" if log_scale else ""))
    plt.xlabel("feature dimension (218)")
    plt.ylabel("feature index (150)")
    plt.colorbar(label="value" + (" (log1p)" if log_scale else ""))
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved to: {save_path}")

    plt.show()


#----reading meta data
data = ds.load('./exp_data/DATA_20260123_Flowey4bottom_DENSITY-SQ-N21_twinData0012_0003_meta.ds')

inspect_datadict_summary(data)
#plot_full_power_spectrum(data, log_scale=True, save_path="./outputs/full_power_spectrum3.png")

"""
#----reading ds data
data = ds.load("./exp_data/DATA_20260123_Flowey4bottom_DENSITY-SQ-N21_twinData0012_0001.ds")
inspect_dataset_summary(data)


for i in range(10):
    show_sample(
        data,
        idx=i,
        log_raw=True,
        save_path=f"outputs/exp_sample_{i:04d}.png"
    )




data._raw = data.raw.astype(int) # change the number type to int from unsigned int
# only needed for LL data
 
data.raw # access the underlying numpy array
data.wl # use axis names as attributes to get the values for a given axis, like wavelength here
data.take(label=123) # slice along the label axis
#data.take_sum("pixel") # sum along the pixel axis
#data.save('file.ds') # save a ds file
data.metadata # dictionary of metadata, like background and integration

print("Raw data shape:", data.raw.shape)
print("Axes and their values:")
for ax in data.axes:
    values = getattr(data, ax)
    print(f"  {ax}: shape={values.shape}, dtype={values.dtype}")

print("Metadata:")
for k, v in data.metadata.items():
    print(f"  {k}: {v}")

print("Cuts:")
for k, v in data.cut.items():
    print(f"  {k}: {v}")

"""
