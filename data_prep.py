# PyTorch / torchvision augmentation pipelines that output 280x280 uint8 (0–255),
# plus a K=4 wrapper that deterministically generates 4 variants per base image.

import random
from dataclasses import dataclass
from typing import Callable, Tuple, Any, Optional, List, Dict
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image

import numpy as np
from torch.utils.data import Subset
from collections import defaultdict
from pathlib import Path
import pandas as pd
# -----------------------------
# Utilities: deterministic K variants
# -----------------------------
def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@dataclass
class KAugmentedDataset(Dataset):
    """
    Wrap any (image, label) dataset to produce K deterministic augmented variants per image.
    Length becomes len(base) * K.
    """
    base: Dataset
    transform: Callable[[Image.Image], torch.Tensor]
    K: int = 4
    base_seed: int = 12345

    def __len__(self) -> int:
        return len(self.base) * self.K

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Any]:
        base_idx = idx // self.K
        k = idx % self.K

        # Save RNG states so we don't disturb global randomness
        py_state = random.getstate()
        cpu_state = torch.get_rng_state()

        # Deterministic per (base_idx, k)
        seed = (self.base_seed * 1000003) ^ (base_idx * 1009) ^ (k * 9176)
        _seed_everything(seed)

        x, y = self.base[base_idx]
        # torchvision datasets often return PIL already; if tensor, convert to PIL
        if isinstance(x, torch.Tensor):
            # assume CHW, 0..1 or 0..255; convert robustly
            if x.dtype != torch.uint8:
                x = (x.clamp(0, 1) * 255).to(torch.uint8)
            x = F.to_pil_image(x)
        elif not isinstance(x, Image.Image):
            raise TypeError(f"Unsupported image type: {type(x)}")

        out = self.transform(x)

        # Restore RNG states
        random.setstate(py_state)
        torch.set_rng_state(cpu_state)

        return out, y

@dataclass
class KAugmentedDatasetWithClean(Dataset):
    """
    Wrap any (image, label) dataset to produce:
      - 1 clean (no augmentation) variant (k=0)
      - K deterministic augmented variants (k=1..K)
    Length becomes len(base) * (K+1).
    """
    base: Dataset
    clean_transform: Callable[[Image.Image], torch.Tensor]
    transform: Callable[[Image.Image], torch.Tensor]   # augmented transform
    K: int = 4
    base_seed: int = 12345

    def __len__(self) -> int:
        return len(self.base) * (self.K + 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Any]:
        base_idx = idx // (self.K + 1)
        k = idx % (self.K + 1)

        x, y = self.base[base_idx]

        # torchvision datasets often return PIL already; if tensor, convert to PIL
        if isinstance(x, torch.Tensor):
            if x.dtype != torch.uint8:
                x = (x.clamp(0, 1) * 255).to(torch.uint8)
            x = F.to_pil_image(x)
        elif not isinstance(x, Image.Image):
            raise TypeError(f"Unsupported image type: {type(x)}")

        if k == 0:
            # Clean, no randomness
            out = self.clean_transform(x)
            return out, y

        # For augmented variants, keep determinism and preserve global RNG state
        py_state = random.getstate()
        cpu_state = torch.get_rng_state()

        seed = (self.base_seed * 1000003) ^ (base_idx * 1009) ^ (k * 9176)
        _seed_everything(seed)

        out = self.transform(x)

        random.setstate(py_state)
        torch.set_rng_state(cpu_state)

        return out, y


class RandomGridMaskFillCoarse:
    """
    With probability p_apply, apply a coarse random binary mask M and random fill O:

        y = x * M + O * (1 - M)

    - grid = number of blocks per dimension (e.g. grid=4 -> coarse 70x70)
    - M_coarse ~ Bernoulli(keep_prob)
    - O_coarse ~ Uniform{0..255}
    - Both are upsampled to HxW by repeat_interleave(grid)
    - Otherwise, return x unchanged

    Input/Output: torch.uint8 tensor in [0,255], shape [C,H,W] or [H,W]
    """
    def __init__(
        self,
        H: int = 280,
        W: int = 280,
        grid_min: int = 2,
        grid_max: int = 140,
        grid_step: int = 2,
        p_apply: float = 0.5,     # probability to apply the whole masking block
        keep_prob: float = 0.5,   # probability M=1 (keep original pixel) within the coarse grid
        per_channel: bool = False # if True, different M/O per channel
    ):
        self.H = H
        self.W = W
        self.p_apply = float(p_apply)
        self.keep_prob = float(keep_prob)
        self.per_channel = per_channel

        # grids in {2,4,...,140} (step=2) that divide H and W
        grids = list(range(grid_min, grid_max + 1, grid_step))
        grids = [g for g in grids if (H % g == 0 and W % g == 0)]
        if not grids:
            raise ValueError(f"No valid grids found that divide {H}x{W} in the given range.")
        self.grids = grids

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 input, got {x.dtype}")

        squeeze_back = False
        if x.ndim == 2:
            x = x.unsqueeze(0)  # [1,H,W]
            squeeze_back = True
        elif x.ndim != 3:
            raise ValueError(f"Expected [H,W] or [C,H,W], got {tuple(x.shape)}")

        C, H, W = x.shape
        if H != self.H or W != self.W:
            raise ValueError(f"Expected {self.H}x{self.W}, got {H}x{W}")

        # Apply the whole block with probability p_apply (one decision per image)
        if torch.rand((), device=x.device) >= self.p_apply:
            return x.squeeze(0) if squeeze_back else x

        # Pick grid (deterministic under your seeding)
        grid = self.grids[torch.randint(0, len(self.grids), (1,), device=x.device).item()]
        h0, w0 = H // grid, W // grid  # e.g. grid=4 -> 70x70

        # Coarse random mask M (1 keep, 0 replace)
        if self.per_channel:
            M0 = torch.rand((C, h0, w0), device=x.device)  # ∈ (0,1)

        else:
            M0 = torch.rand((1, h0, w0), device=x.device)  # ∈ (0,1)
            M0 = M0.expand(C, -1, -1)

        # Coarse random fill O in [0,255]
        if self.per_channel:
            O0 = torch.randint(0, 256, (C, h0, w0), device=x.device, dtype=torch.uint8)
        else:
            O0 = torch.randint(0, 256, (1, h0, w0), device=x.device, dtype=torch.uint8)
            O0 = O0.expand(C, -1, -1)

        # Upsample both to HxW by tiling (exact, since grid divides 280)
        M = M0.repeat_interleave(grid, dim=1).repeat_interleave(grid, dim=2)  # float [C,H,W]
        O = O0.repeat_interleave(grid, dim=1).repeat_interleave(grid, dim=2)  # uint8 [C,H,W]

        # y = x*M + O*(1-M)
        y = x.to(torch.float32) * M + O.to(torch.float32) * (1.0 - M)
        y = y.clamp(0, 255).to(torch.uint8)

        return y.squeeze(0) if squeeze_back else y


def pil_to_uint8_tensor(img: Image.Image) -> torch.Tensor:
    """
    Output: torch.uint8 tensor with shape [1,280,280] (grayscale) or [3,280,280] if RGB,
    values 0..255.
    """
    return T.PILToTensor()(img)  # returns uint8 0..255



def invert_uint8(x: torch.Tensor) -> torch.Tensor:
    # x: uint8 tensor in [0,255]
    return 255 - x


# -----------------------------
# Dataset-specific transforms (ALL output uint8, 280x280, grayscale by default)
# -----------------------------
def fashion_mnist_transform(
    size: int = 280,
    invert: bool = False,
):
    transforms = [
        T.Grayscale(num_output_channels=1),
        T.Resize((280, 280), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomAffine(
            degrees=10,
            translate=(0.08, 0.08),
            scale=(0.95, 1.05),
            shear=0,
            fill=0,
        ),
        T.ColorJitter(contrast=0.2),
        RandomPasteToCanvas(size=size, fill=0),
        pil_to_uint8_tensor,  # -> uint8 [1,280,280]
        RandomGridMaskFillCoarse(
            H=280, W=280,
            grid_min=2, grid_max=280, grid_step=2,
            p_apply=0.5,
            keep_prob=0.5,
            per_channel=False
        ),
    ]

    if invert:
        transforms.append(T.Lambda(invert_uint8))

    return T.Compose(transforms)


    
def fashion_mnist_clean_transform(
    size: int = 280,
    invert: bool = False,
) -> Callable[[Image.Image], torch.Tensor]:

    transforms = [
        T.Grayscale(num_output_channels=1),
        T.Resize((280, 280), interpolation=T.InterpolationMode.BICUBIC),
        pil_to_uint8_tensor,
    ]

    if invert:
        transforms.append(T.Lambda(invert_uint8))

    return T.Compose(transforms)


def breakhis_clean_transform(size: int = 280):
    return T.Compose([
        T.Lambda(lambda im: im.convert("L")),        # grayscale
        ResizePadSquarePIL(size=size),               # deterministic resize+pad
        pil_to_uint8_tensor,                         # uint8 [1,280,280]
    ])

def breakhis_aug_transform(size: int = 280):
    return T.Compose([
        T.Lambda(lambda im: im.convert("L")),        # grayscale
        T.RandomResizedCrop(
            size=(size, size),
            scale=(0.7, 1.0),
            ratio=(0.85, 1.18),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        # 90-degree rotations (histology-safe)
        T.RandomChoice([
            T.Lambda(lambda im: im),
            T.Lambda(lambda im: im.rotate(90, resample=Image.BICUBIC)),
            T.Lambda(lambda im: im.rotate(180, resample=Image.BICUBIC)),
            T.Lambda(lambda im: im.rotate(270, resample=Image.BICUBIC)),
        ]),
        # small extra affine (optional but fine)
        T.RandomAffine(
            degrees=5,
            translate=(0.03, 0.03),
            scale=(0.95, 1.05),
            shear=0,
            fill=0,
        ),
        T.ColorJitter(contrast=0.1),                 # mild contrast only
        pil_to_uint8_tensor,                         # uint8 [1,280,280]
    ])



def ham_clean_transform(size: int = 280, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        pil_to_uint8_tensor,  # -> uint8 [1,H,W]
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)


def ham_aug_transform(size: int = 280, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.RandomResizedCrop(
            size=(size, size),
            scale=(0.7, 1.0),
            ratio=(0.85, 1.18),
            interpolation=T.InterpolationMode.BICUBIC,
        ),
        T.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            shear=0,
            fill=0,
        ),
        T.ColorJitter(contrast=0.1),
        pil_to_uint8_tensor,
        # Optional: your random grid mask module (if you want it for HAM too)
        RandomGridMaskFillCoarse(
            H=280, W=280,
            grid_min=2, grid_max=280, grid_step=2,
            p_apply=0.5,
            keep_prob=0.5,
            per_channel=False
        ),
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)



def omniglot_clean_transform(size: int = 280, inner: int = 140, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.Resize((inner, inner), interpolation=T.InterpolationMode.BICUBIC),
        # For clean version, paste should be deterministic. If your RandomPasteToCanvas is random,
        # do NOT use it here. If you have CenterPasteToCanvas, use that instead.
        # If you don't, simplest is just resize directly to 280x280:
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        pil_to_uint8_tensor,
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)

class RandomPasteToCanvas:
    """
    Take a (smaller) PIL image and paste onto a size x size canvas at a random location.
    Good for tiny images like FashionMNIST / Omniglot to avoid unnatural full-frame upscaling.
    """
    def __init__(self, size: int = 280, fill: int = 0):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        canvas = Image.new(img.mode, (self.size, self.size), color=self.fill)
        w, h = img.size
        if w > self.size or h > self.size:
            # If bigger, center-crop first
            img = F.center_crop(img, [min(h, self.size), min(w, self.size)])
            w, h = img.size

        max_x = self.size - w
        max_y = self.size - h
        x0 = random.randint(0, max_x) if max_x > 0 else 0
        y0 = random.randint(0, max_y) if max_y > 0 else 0
        canvas.paste(img, (x0, y0))
        return canvas


def omniglot_aug_transform(size: int = 280, inner: int = 140, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.Resize((inner, inner), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomAffine(
            degrees=15,
            translate=(0.10, 0.10),
            scale=(0.9, 1.1),
            shear=0,
            fill=0,
        ),
        T.ColorJitter(contrast=0.3),
        # If you want location jitter, use RandomPasteToCanvas here (random is OK for aug)
        #RandomPasteToCanvas(size=size, fill=0),
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        pil_to_uint8_tensor,
        RandomGridMaskFillCoarse(
            H=280, W=280,
            grid_min=2, grid_max=280, grid_step=2,
            p_apply=0.5,
            keep_prob=0.5,
            per_channel=False
        ),
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)



IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

class BreakHisBase(Dataset):
    """
    Expects root like:
      .../BreaKHis_v1/histology_slides/breast/
        benign/SOB/.../*.png
        malignant/SOB/.../*.png

    Labels:
      benign -> 0
      malignant -> 1

    Returns (PIL_image_RGB, label) if transform is None,
    or (transform(PIL_image_RGB), label) otherwise.
    """
    def __init__(self, root: str, transform: Optional[Callable] = None):
        self.root = Path(root)
        self.transform = transform

        self.samples: List[Tuple[Path, int]] = []

        for cls_name, y in [("benign", 0), ("malignant", 1)]:
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing folder: {cls_dir}")

            for p in cls_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    self.samples.append((p, y))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


class HAM10000Base(Dataset):
    """
    Base HAM10000 dataset that joins images with metadata.

    Parameters
    ----------
    images_root : str
        Directory containing images (can be nested, we scan recursively).
    metadata_path : str
        Path to HAM10000 metadata file (.csv or .tab).
        Must contain at least columns: 'image_id' and 'dx'.
    transform : optional callable
        Applied to the PIL image.

    Returns
    -------
    (image, label) where:
      - image: PIL RGB (if transform is None) else transform output
      - label: int in [0..6] corresponding to dx class
    """
    def __init__(
        self,
        images_root: str,
        metadata_path: str,
        transform: Optional[Callable] = None,
        strict_missing: bool = True,
    ):
        self.images_root = Path(images_root)
        self.metadata_path = Path(metadata_path)
        self.transform = transform
        self.strict_missing = strict_missing

        if not self.images_root.exists():
            raise FileNotFoundError(f"images_root not found: {self.images_root}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"metadata_path not found: {self.metadata_path}")

        # Load metadata (csv or tab)
        # Robust: auto-detect delimiter (comma vs tab)
        df = pd.read_csv(self.metadata_path, sep=None, engine="python")


        if "image_id" not in df.columns or "dx" not in df.columns:
            raise ValueError(f"Metadata must contain columns 'image_id' and 'dx'. Found: {list(df.columns)}")

        # Build image_id -> filepath mapping by scanning images_root
        id_to_path: Dict[str, Path] = {}
        for p in self.images_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                # filenames are like ISIC_0024306.jpg; image_id is usually without extension
                id_to_path[p.stem] = p

        # Define dx class mapping (7 classes)
        # Common dx values: akiec, bcc, bkl, df, mel, nv, vasc
        classes = sorted(df["dx"].dropna().unique().tolist())
        # Keep canonical order if present
        canonical = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
        if set(canonical).issubset(set(classes)):
            self.class_names = canonical
        else:
            self.class_names = classes  # fallback
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        # Build samples list (path, label)
        samples: List[Tuple[Path, int]] = []
        missing = 0
        for _, row in df.iterrows():
            image_id = str(row["image_id"])
            dx = row["dx"]
            if pd.isna(dx):
                continue
            if image_id not in id_to_path:
                missing += 1
                if strict_missing:
                    continue
                else:
                    continue
            y = self.class_to_idx[str(dx)]
            samples.append((id_to_path[image_id], y))

        if len(samples) == 0:
            raise RuntimeError("No samples built — check images_root and metadata_path.")
        if strict_missing and missing > 0:
            print(f"[HAM10000Base] Warning: {missing} metadata rows had missing image files and were skipped.")

        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y


from torchvision.datasets import Omniglot

class OmniglotWithClass(Dataset):
    """
    Robust Omniglot loader:
      - scans <root>/omniglot-py/images_background or images_evaluation
      - class = alphabet/character folder
      - returns (PIL grayscale image, class_id)
    """
    def __init__(self, root: str, background: bool = True, download: bool = True):
        # ensure dataset is downloaded/available
        self.ds = Omniglot(root=root, background=background, download=download, transform=None)

        base_dir = Path(root) / "omniglot-py" / ("images_background" if background else "images_evaluation")
        if not base_dir.exists():
            raise FileNotFoundError(f"Omniglot folder not found: {base_dir}")

        samples = []
        class_keys = []

        # Omniglot structure: base_dir / alphabet / character / *.png
        for alphabet_dir in sorted(base_dir.iterdir()):
            if not alphabet_dir.is_dir():
                continue
            for char_dir in sorted(alphabet_dir.iterdir()):
                if not char_dir.is_dir():
                    continue
                key = f"{alphabet_dir.name}/{char_dir.name}"
                for img_path in sorted(char_dir.glob("*.png")):
                    samples.append(img_path)
                    class_keys.append(key)

        if len(samples) == 0:
            raise RuntimeError(f"No .png images found under {base_dir}")

        uniq = sorted(set(class_keys))
        self.class_to_idx = {k: i for i, k in enumerate(uniq)}
        self.labels = [self.class_to_idx[k] for k in class_keys]
        self.paths = samples

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        y = self.labels[idx]
        img = Image.open(path).convert("L")
        return img, y






def save_augmented_dataset_to_npz(
    dataset,
    filename: str,
    batch_size: int = 32,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
    verbose: bool = True,
):
    """
    Save a PyTorch dataset that returns (image, label) to a compressed .npz file.

    Assumptions:
    - image is a torch.Tensor of shape [1, H, W] or [H, W]
    - dtype is torch.uint8
    - value range is 0..255

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Dataset such as KAugmentedDataset.
    filename : str
        Output .npz filename (ignored if chunk_size is not None).
    batch_size : int
        DataLoader batch size.
    num_workers : int
        Number of DataLoader workers.
    chunk_size : Optional[int]
        If set, saves multiple files with at most `chunk_size` samples each:
        filename_000.npz, filename_001.npz, ...
    verbose : bool
        Print progress.
    """

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    def flush_chunk(arr_list, chunk_id):
        arr = np.concatenate(arr_list, axis=0)
        out_name = filename if chunk_size is None else f"{filename}_{chunk_id:03d}.npz"
        np.savez_compressed(out_name, data=arr)
        if verbose:
            print(f"[saved] {out_name} | shape={arr.shape} dtype={arr.dtype}")

    buffer = []
    buffered = 0
    chunk_id = 0

    for i, (x, _) in enumerate(loader):
        # x: [B, 1, H, W] or [B, H, W]
        if x.ndim == 4:
            x = x.squeeze(1)

        # Safety checks (cheap)
        if x.dtype != torch.uint8:
            raise ValueError(f"Expected uint8 tensor, got {x.dtype}")
        if x.min() < 0 or x.max() > 255:
            raise ValueError("Data outside [0,255]")

        x_np = x.cpu().numpy()  # [B, H, W]
        buffer.append(x_np)
        buffered += x_np.shape[0]

        if chunk_size is not None and buffered >= chunk_size:
            flush_chunk(buffer, chunk_id)
            buffer.clear()
            buffered = 0
            chunk_id += 1

        if verbose and (i % 50 == 0):
            print(f"Processed {i * batch_size} samples")

    # Flush remaining data
    if buffer:
        flush_chunk(buffer, chunk_id)

    if verbose:
        print("Done.")



def mnist_clean_transform(size: int = 280, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        pil_to_uint8_tensor,
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)


def mnist_aug_transform(size: int = 280, invert: bool = False):
    tfs = [
        T.Grayscale(num_output_channels=1),
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomAffine(
            degrees=10,
            translate=(0.08, 0.08),
            scale=(0.95, 1.05),
            shear=0,
            fill=0,
        ),
        T.ColorJitter(contrast=0.2),
        # If you want spatial jitter like FMNIST:
        # RandomPasteToCanvas(size=size, fill=0),
        pil_to_uint8_tensor,
        # Optional masking like FMNIST:
        # Optional: your random grid mask module (if you want it for HAM too)
        RandomGridMaskFillCoarse(
            H=280, W=280,
            grid_min=2, grid_max=280, grid_step=2,
            p_apply=0.5,
            keep_prob=0.5,
            per_channel=False
        ),
    ]
    if invert:
        tfs.append(T.Lambda(lambda x: 255 - x))
    return T.Compose(tfs)

def subsample_fmnist_per_class(dataset, n_per_class=2000, seed=123):
    """
    Returns a Subset of FashionMNIST with exactly n_per_class images per class.
    """
    rng = np.random.default_rng(seed)

    class_to_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset):
        class_to_indices[label].append(idx)

    selected_indices = []
    for label, indices in class_to_indices.items():
        if len(indices) < n_per_class:
            raise ValueError(f"Class {label} has only {len(indices)} samples")
        chosen = rng.choice(indices, size=n_per_class, replace=False)
        selected_indices.extend(chosen.tolist())

    return Subset(dataset, selected_indices)



def subsample_per_class(dataset, n_per_class=200, seed=123):
    rng = np.random.default_rng(seed)
    label_to_indices = defaultdict(list)

    for i in range(len(dataset)):
        _, y = dataset[i]
        label_to_indices[int(y)].append(i)

    selected = []
    for y, idxs in label_to_indices.items():
        chosen = rng.choice(idxs, size=n_per_class, replace=False)
        selected.extend(chosen.tolist())

    return Subset(dataset, selected)



def prepare_and_save_fashion_mnist_npz(
    out_npz_path: str,
    save: bool = False,
    root: str = "./data",
    train: bool = True,
    download: bool = True,
    size: int = 280,
    n_per_class: Optional[int] = 2000,   # set None to use full dataset
    subsample_seed: int = 123,
    K: int = 2,
    base_seed: int = 12345,
    invert: bool = True,
    batch_size: int = 128,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
):
    """
    End-to-end utility:
      1) load FashionMNIST
      2) optional balanced subsample (n_per_class per class)
      3) wrap with KAugmentedDatasetWithClean (1 clean + K deterministic augs)
      4) save to compressed NPZ with key "data"

    Requires these to be defined in your codebase:
      - subsample_fmnist_per_class(dataset, n_per_class, seed)
      - KAugmentedDatasetWithClean
      - fashion_mnist_clean_transform(size, invert=...)
      - fashion_mnist_transform(size, invert=...)
      - save_augmented_dataset_to_npz(dataset, filename, batch_size, num_workers, chunk_size, ...)
    """
    from torchvision.datasets import FashionMNIST
    # 1) Load base dataset
    base_fmnist = FashionMNIST(root=root, train=train, download=download)

    # 2) Optional subsample
    base = base_fmnist
    if n_per_class is not None:
        base = subsample_fmnist_per_class(
            base_fmnist,
            n_per_class=n_per_class,
            seed=subsample_seed
        )

    # 3) Wrap with clean + K deterministic augmentations
    fmnist_dataset = KAugmentedDatasetWithClean(
        base=base,
        clean_transform=fashion_mnist_clean_transform(size, invert=invert),
        transform=fashion_mnist_transform(size, invert=invert),
        K=K,
        base_seed=base_seed
    )

    if save:
        # 4) Save to NPZ
        save_augmented_dataset_to_npz(
            dataset=fmnist_dataset,
            filename=out_npz_path,
            batch_size=batch_size,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

    return fmnist_dataset


def prepare_and_save_breakhis_npz(
    out_npz_path: str,
    save: bool = False,
    breakhis_root: str = "./data/BreaKHis/BreaKHis_v1/histology_slides/breast",
    size: int = 280,
    n_per_class: Optional[int] = 2400,   # set None to use full dataset
    subsample_seed: int = 123,
    K: int = 2,
    base_seed: int = 12345,
    batch_size: int = 128,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
    print_total: bool = True,
):
    """
    End-to-end utility:
      1) load BreaKHis from the extracted folder structure
      2) optional balanced subsample (n_per_class per class)
      3) wrap with KAugmentedDatasetWithClean (1 clean + K deterministic augs)
      4) save to compressed NPZ with key "data"

    Requires these to be defined in your codebase:
      - BreakHisBase(root, transform=None)
      - subsample_per_class(dataset, n_per_class, seed)
      - KAugmentedDatasetWithClean
      - breakhis_clean_transform(size)
      - breakhis_aug_transform(size)
      - save_augmented_dataset_to_npz(...)
    """

    # 1) Load base dataset (no transform here; wrapper applies transforms)
    base_breakhis = BreakHisBase(root=breakhis_root, transform=None)

    if print_total:
        print("Total images:", len(base_breakhis))  # typically ~9k depending on version

    # 2) Optional subsample
    base = base_breakhis
    if n_per_class is not None:
        base = subsample_per_class(base_breakhis, n_per_class=n_per_class, seed=subsample_seed)

    # 3) Wrap with clean + K deterministic augmentations
    breakhis_dataset = KAugmentedDatasetWithClean(
        base=base,
        clean_transform=breakhis_clean_transform(size),
        transform=breakhis_aug_transform(size),
        K=K,
        base_seed=base_seed,
    )
    if save:
        # 4) Save to NPZ
        save_augmented_dataset_to_npz(
            dataset=breakhis_dataset,
            filename=out_npz_path,
            batch_size=batch_size,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

    return breakhis_dataset


def prepare_and_save_ham10000_npz(
    out_npz_path: str,
    save: bool = False,
    images_root: str = "./data/HAM10000/images",
    metadata_path: str = "./data/HAM10000/HAM10000_metadata.tab",
    size: int = 280,
    n_per_class: Optional[int] = None,  # e.g. 500; None = use all
    subsample_seed: int = 123,
    K: int = 2,
    base_seed: int = 12345,
    invert: bool = False,
    batch_size: int = 128,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
):
    """
    End-to-end HAM10000 preparation:
      - load base HAM10000 (images + metadata)
      - optional balanced subsample per class
      - wrap with KAugmentedDatasetWithClean (1 clean + K deterministic augs)
      - save to .npz (key: 'data')
    """

    base_ham = HAM10000Base(images_root=images_root, metadata_path=metadata_path, transform=None)
    print("Total HAM10000 images (matched to metadata):", len(base_ham))

    base = base_ham
    if n_per_class is not None:
        base = subsample_per_class(base_ham, n_per_class=n_per_class, seed=subsample_seed)
        print("After balanced subsample:", len(base))

    ham_dataset = KAugmentedDatasetWithClean(
        base=base,
        clean_transform=ham_clean_transform(size=size, invert=invert),
        transform=ham_aug_transform(size=size, invert=invert),
        K=K,
        base_seed=base_seed,
    )

    if save:
        save_augmented_dataset_to_npz(
            dataset=ham_dataset,
            filename=out_npz_path,
            batch_size=batch_size,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

    return ham_dataset

def subsample_per_class_from_labels(labels, n_per_class: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    label_to_indices = defaultdict(list)

    for i, y in enumerate(labels):
        label_to_indices[int(y)].append(i)

    selected = []
    for y, idxs in label_to_indices.items():
        if len(idxs) < n_per_class:
            raise ValueError(f"Class {y} has only {len(idxs)} samples, < {n_per_class}.")
        chosen = rng.choice(idxs, size=n_per_class, replace=False)
        selected.extend(chosen.tolist())

    return selected

def prepare_and_save_omniglot_npz(
    out_npz_path: str,
    save: bool = False,
    root: str = "./data",
    background: bool = True,         # True=964 classes, False=659 classes
    n_per_class: int = 20,
    subsample_seed: int = 123,
    size: int = 280,
    inner: int = 140,
    K: int = 2,
    base_seed: int = 12345,
    invert: bool = False,
    batch_size: int = 128,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
):
    from torchvision.datasets import Omniglot
    # 1) Load Omniglot with class labels
    base_omni = OmniglotWithClass(root=root, background=background, download=True)

    selected_idx = subsample_per_class_from_labels(base_omni.labels, n_per_class=20, seed=subsample_seed)
    base_omni_n = Subset(base_omni, selected_idx)

    # 3) Wrap: 1 clean + K deterministic augmented
    omni_dataset = KAugmentedDatasetWithClean(
        base=base_omni_n,
        clean_transform=omniglot_clean_transform(size=size, inner=inner, invert=invert),
        transform=omniglot_aug_transform(size=size, inner=inner, invert=invert),
        K=K,
        base_seed=base_seed,
    )

    if save:
        # 4) Save
        save_augmented_dataset_to_npz(
            dataset=omni_dataset,
            filename=out_npz_path,
            batch_size=batch_size,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

    print("Base Omniglot images:", len(base_omni))
    print("Sampled images:", len(base_omni_n))
    print("Saved total (clean+augs):", len(omni_dataset))

    return omni_dataset

def prepare_and_save_mnist_npz(
    out_npz_path: str,
    save: bool = False,
    root: str = "./data",
    train: bool = True,
    download: bool = True,
    size: int = 280,
    n_per_class: int = 20,
    subsample_seed: int = 123,
    K: int = 2,
    base_seed: int = 12345,
    invert: bool = False,
    batch_size: int = 128,
    num_workers: int = 4,
    chunk_size: Optional[int] = None,
):
    """
    End-to-end MNIST prep:
      - load MNIST
      - sample exactly 20 examples per class (balanced)
      - wrap with KAugmentedDatasetWithClean (1 clean + K deterministic augs)
      - save to .npz (key 'data')

    Requires these to be defined in your codebase:
      - KAugmentedDatasetWithClean
      - save_augmented_dataset_to_npz
      - pil_to_uint8_tensor
    """
    from torchvision.datasets import MNIST
    base_mnist = MNIST(root=root, train=train, download=download)

    #selected_idx = subsample_per_class_indices(base_mnist, n_per_class=n_per_class, seed=subsample_seed)
    #base_mnist_small = Subset(base_mnist, selected_idx)

    # 2) Optional subsample
    base = base_mnist
    if n_per_class is not None:
        base = subsample_per_class(
            base_mnist,
            n_per_class=n_per_class,
            seed=subsample_seed
        )
    
    mnist_dataset = KAugmentedDatasetWithClean(
        base=base,
        clean_transform=mnist_clean_transform(size=size, invert=invert),
        transform=mnist_aug_transform(size=size, invert=invert),
        K=K,
        base_seed=base_seed,
    )

    if save:
        save_augmented_dataset_to_npz(
            dataset=mnist_dataset,
            filename=out_npz_path,
            batch_size=batch_size,
            num_workers=num_workers,
            chunk_size=chunk_size,
        )

    print("Base MNIST:", len(base_mnist))
    print("Sampled MNIST (20/class):", len(base))
    print("Saved total (clean+augs):", len(mnist_dataset))

    return mnist_dataset 

def show_multiple(
    ds,
    base_indices,
    K=2,
    save_path="preview.png",
    dpi=150,
):
    import matplotlib.pyplot as plt
    
    n = len(base_indices)
    group_size = K + 1

    plt.figure(figsize=(3 * group_size, 3 * n))
    for r, base_idx in enumerate(base_indices):
        for k in range(group_size):
            x, _ = ds[base_idx * group_size + k]
            img = x.squeeze(0).cpu().numpy()

            plt.subplot(n, group_size, r * group_size + k + 1)
            plt.imshow(img, cmap="gray")
            plt.axis("off")
            if r == 0:
                plt.title("clean" if k == 0 else f"aug {k}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()




def show_multiple_from_npz(
    npz_path,
    base_indices,
    K=2,
    save_path="preview_npz.png",
    dpi=150,
):
    """
    Visualize clean + K augmented versions for multiple base images
    from a saved .npz file.

    Assumes data is stored as:
      [clean, aug1, aug2] per base image (grouped contiguously).

    Parameters
    ----------
    npz_path : str
        Path to .npz file containing key 'data'
    base_indices : list[int]
        Base image indices to visualize
    K : int
        Number of augmented versions per image
    save_path : str
        Output image filename
    dpi : int
        DPI for saved figure
    """
    import matplotlib.pyplot as plt
    
    data = np.load(npz_path)["data"]  # shape (N, H, W), uint8
    group_size = K + 1
    n = len(base_indices)

    plt.figure(figsize=(3 * group_size, 3 * n))

    for r, base_idx in enumerate(base_indices):
        start = base_idx * group_size
        imgs = data[start : start + group_size]

        for k, img in enumerate(imgs):
            plt.subplot(n, group_size, r * group_size + k + 1)
            plt.imshow(img, cmap="gray")
            plt.axis("off")
            if r == 0:
                plt.title("clean" if k == 0 else f"aug {k}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


# -----------------------------
# Example usage (plug into your existing torchvision datasets)
# -----------------------------
if __name__ == "__main__":
    
    datasets = ["fashion_mnist", "mnist", "omniglot", "breakhis", "ham"]
    select = "omniglot"
    
    if select == "fashion_mnist":
        #--------------------------prepare fashionmnist----------------------------------
    
        ds = prepare_and_save_fashion_mnist_npz(
            save=True,
            out_npz_path="./data_for_measure/fashion_mnist_ori+2augs.npz",
            root="./data",
            n_per_class=2000,
            invert=False, #inverse background or not
            K=2,
            base_seed=12345,
            batch_size=128,
            num_workers=4,
            chunk_size=None,
        )
        print("Saved samples:", len(ds))

        #visualize from ds
        show_multiple(
            ds,
            base_indices=[1000, 2000, 4200], # indices within [0, 20,000)
            K=2,
            save_path="./outputs/fashion_mnist_clean_and_augs.png",
        )
        """
        #visualize from npz
        show_multiple_from_npz(
            npz_path="./data_for_measure/fashion_mnist_inverse_ori+2augs.npz",
            base_indices=[1000, 2000, 4200],
            K=2,
            save_path="./outputs/fashion_mnist_from_npz.png",
        )
        """
    elif select == "breakhis":
        #--------------------------prepare breakhis (mask is not included in augmentations)----------------------------------
        ds = prepare_and_save_breakhis_npz(
            save=False,
            out_npz_path="./data_for_measure/breakhis_ori+2augs.npz",
            breakhis_root="./data/BreaKHis/BreaKHis_v1/histology_slides/breast",
            n_per_class=2400, # two classes in total
            K=2,
            base_seed=12345,
            batch_size=128,
            num_workers=4,
            chunk_size=None,
            print_total=True,
        )
        print("Saved samples:", len(ds))

        #visualize from ds
        show_multiple(
            ds,
            base_indices=[1000, 2000, 4200], # indices within [0, 4800)
            K=2,
            save_path="./outputs/breakhis_clean_and_augs.png",
        )
        
    elif select == "ham":
        """
        HAM10000 has 7 classes with the following approximate counts (these are standard and match the metadata you loaded):
        Class (dx)	Meaning	Images
        nv	Melanocytic nevi	6,705
        mel	Melanoma	1,113
        bkl	Benign keratosis	1,099
        bcc	Basal cell carcinoma	514
        akiec	Actinic keratoses	327
        vasc	Vascular lesions	142
        df	Dermatofibroma	115 
        """
        ds = prepare_and_save_ham10000_npz(
            save=False,
            out_npz_path="./data_for_measure/ham10k_ori+2augs.npz",
            images_root="./data/HAM10000/images",
            metadata_path="./data/HAM10000/HAM10000_metadata",
            n_per_class=115,     # optional; None to use all
            K=2,
            invert=False,
            batch_size=128,
            num_workers=4,
        )
        
        print("Saved samples:", len(ds))

        #visualize from ds
        show_multiple(
            ds,
            base_indices=[100, 200, 420], # indices within [0, 805)
            K=2,
            save_path="./outputs/ham10k_clean_and_augs.png",
        )
    
    elif select == "omniglot":
        ds = prepare_and_save_omniglot_npz(
            save=False,
            out_npz_path="./data_for_measure/omniglot_ori+2augs.npz",
            root="./data",
            background=True,     # training split (964 classes)
            n_per_class=20,
            K=2,
            invert=False,
        )
        #visualize from ds
        show_multiple(
            ds,
            base_indices=[1000, 2000, 4200], # indices within [0, 19280)
            K=2,
            save_path="./outputs/omniglot_clean_and_augs.png",
        )
    
    elif select == "mnist":
        
        ds = prepare_and_save_mnist_npz(
            save=True,
            out_npz_path="./data_for_measure/mnist_ori+2augs.npz",
            root="./data",
            n_per_class=20,
            K=2,
            invert=False,
        )
        #visualize from ds
        show_multiple(
            ds,
            base_indices=[10, 20, 42], # indices within [0, 200)
            K=2,
            save_path="./outputs/mnist_clean_and_augs.png",
        )
    
    """
    
    # Load npz
    npz = np.load("./data_for_measure/fashion_mnist_ori+2augs.npz")
    print(npz)
    # Extract only the data array
    #data = npz["data"]   # shape (N, 280, 280), dtype uint8

    # Save as .npy
    #np.save("./data_for_measure/fashion_mnist_ori+2augs.npy", data)
    """
    