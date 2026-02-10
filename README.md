# Digital Twin Training Pipeline

End-to-end pipeline: raw data preparation, shard creation, and model training from scratch.

## Overview

```
raw .ds files  -->  prepare_training_data.py  -->  WebDataset .tar shards
                                                        |
                                                        v
                                          train_student_latent_decoder_scratch.py
                                                        |
                                                        v
                                            x -> student(x) -> z -> decoder(z) -> y_hat
```

- **Student**: ResNet-18 encoder mapping input fields to a latent vector
- **Decoder**: Transposed-conv decoder reconstructing output fields from the latent vector
- No pretrained autoencoder checkpoint required

## Requirements

- Python 3.10+
- PyTorch 2.x
- webdataset
- numpy
- scipy



## Step 2: Prepare Training Data

Converts raw `.ds` files into WebDataset `.tar` shards with gzip-compressed numpy arrays.

```bash
python prepare_training_data.py \
    --src_root /opt/dlami/nvme/data/digital_twin/20260123/ds \
    --out_root /opt/dlami/nvme/data/digital_twin/20260123/prepared_wds
```

### Data format

Each shard contains paired samples stored as gzip-compressed numpy arrays:

- `input.npy.gz` -- input field, uint8 `(280, 280)`
- `output.npy.gz` -- background-subtracted output field, float16 `(150, 218)`

### Prepare arguments

| Argument | Default | Description |
|---|---|---|
| `--src_root` | (required) | Root directory containing raw `.ds` folders |
| `--out_root` | (required) | Output directory for `.tar` shards |
| `--exclude` | `""` | Comma-separated folder names to skip |
| `--only_folders` | `""` | Comma-separated folder names to process (empty = all) |
| `--bg_step` | 10 | Background smoothing kernel size |
| `--samples_per_shard` | 2000 | Max samples per `.tar` shard |
| `--min_time_taken` | 100.0 | Skip samples with `time_taken` below this threshold |

### Excluded folders

The following folders are always excluded from training by `list_shards()`:
- `twinData0000`, `twinData0001`, `twinData0002`

## Step 3: Train

```bash
nohup python train_student_latent_decoder_scratch.py \
    --prepared_wds /opt/dlami/nvme/data/digital_twin/20260123/prepared_wds \
    --out_dir /opt/dlami/nvme/data/digital_twin/20260123/checkpoints_scratch \
    --batch_size 512 \
    --lr 8e-4 \
    --scheduler plateau \
    > /opt/dlami/nvme/data/digital_twin/20260123/checkpoints_scratch/train.log 2>&1 &
```

### Training arguments

#### Required

| Argument | Description |
|---|---|
| `--prepared_wds` | Path to root directory containing WebDataset `.tar` shards |
| `--out_dir` | Directory to save checkpoints (`best.pt` and `last.pt`) |

#### Model

| Argument | Default | Description |
|---|---|---|
| `--latent_dim` | 512 | Dimensionality of the latent vector `z` |
| `--ae_base_ch` | 32 | Base channel count for the decoder conv layers |
| `--ae_bottleneck_ch` | 64 | Channel count at the decoder bottleneck (before/after linear projection) |
| `--ae_dropout` | 0.0 | Dropout rate in decoder conv blocks |

#### Normalization

| Argument | Default | Description |
|---|---|---|
| `--normalize_y` | `standard` | Output normalization: `none` or `standard` (zero-mean, unit-variance) |
| `--y_stat_batches` | 200 | Number of batches used to estimate y mean/std |

#### Training

| Argument | Default | Description |
|---|---|---|
| `--batch_size` | 64 | Training batch size |
| `--epochs` | 200 | Number of training epochs |
| `--lr` | 1e-4 | Learning rate for AdamW |
| `--weight_decay` | 1e-4 | Weight decay for AdamW |
| `--warmup_epochs` | 5 | Linear LR warmup from 1% to full LR |
| `--grad_clip` | 1.0 | Max gradient norm for clipping |
| `--scheduler` | `none` | LR scheduler after warmup: `none` or `plateau` (ReduceLROnPlateau) |

#### Data

| Argument | Default | Description |
|---|---|---|
| `--num_workers` | 4 | DataLoader worker count |
| `--shuffle_buffer` | 5000 | WebDataset shuffle buffer size for training |
| `--train_frac` | 0.9 | Fraction of shards used for training (rest for validation) |
| `--seed` | 123 | Random seed for reproducibility |

## Checkpoints

Two checkpoints are saved to `--out_dir`:

- **`best.pt`** -- model with the lowest validation loss
- **`last.pt`** -- model from the most recent epoch (for crash recovery)


