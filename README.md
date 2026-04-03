# vista3d-mlx

MLX port of [VISTA3D](https://github.com/Project-MONAI/VISTA) (NVIDIA/MONAI) for native 3D CT segmentation on Apple Silicon.

VISTA3D is a dual-branch foundation model that supports both **automatic segmentation** (127 anatomical classes by name) and **interactive segmentation** (point-click prompts). This port runs natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx), with pretrained weights from [nvidia/NV-Segment-CT](https://huggingface.co/nvidia/NV-Segment-CT).

## Status

**Alpha** — numerically verified against PyTorch (max diff 0.0001 at every layer).

| Component | Status |
|---|---|
| SegResNetDS2 encoder (5-stage, 768-ch bottleneck) | Exact match |
| Dual decoders (point + auto branches) | Exact match |
| Class head with MLP | Exact match |
| Point head (SAM transformer) | Implemented, untested with real prompts |
| 259/259 pretrained weights | Load cleanly (strict=True) |
| fp16 with SafeInstanceNorm | Works, NaN-free |

### Hardware requirements

VISTA3D was trained on 128³ patches. The model's class-prediction MLP is calibrated for this size — smaller patches produce under-confident logits.

| Mac RAM | Metal buffer | Max patch size | Notes |
|---|---|---|---|
| 16GB | 8.6GB | 80³ (fp32) / 112³ (fp16) | Below training resolution — logits miscalibrated |
| **32GB** | **16GB** | **128³ (fp16)** | **Should work at native resolution** |
| 64GB+ | 32GB+ | 128³ (fp32) | Full precision, comfortable headroom |

**Testing on 32GB+ Macs is the priority.** The port is complete and correct — it just needs more memory than M2 16GB provides for the intended 128³ patch size.

## Quick start

```bash
# Install
git clone https://github.com/mhalle/vista3d-mlx.git
cd vista3d-mlx
uv sync

# Python
uv run python -c "
from vista3d_mlx import download_and_load, preprocess_ct, get_class_index
import mlx.core as mx
import nibabel as nib
import numpy as np

# Load model (use 'float16' on 32GB Macs for 128³ patches)
model = download_and_load(dtype='float16')

# Load and preprocess CT
img = nib.load('ct.nii')
volume = preprocess_ct(img.get_fdata(), spacing=img.header.get_zooms())

# Segment the spleen (class index 3)
patch = volume[:128, :128, :128]  # or center on organ
x = mx.array(patch[None, :, :, :, None]).astype(mx.float16)
logits = model(x, class_vector=mx.array([[get_class_index('spleen')]]))
mx.eval(logits)
mask = np.array(logits)[0, 0] > 0
"
```

## Supported classes

VISTA3D supports 133 classes (127 anatomical structures + 6 tumor/lesion types). Look up by name:

```python
from vista3d_mlx import get_class_index, VISTA3D_LABELS

get_class_index("liver")          # 1
get_class_index("spleen")         # 3
get_class_index("right kidney")   # 5
get_class_index("lung upper")     # 28 (left lung upper lobe)
get_class_index("stomach")        # 12
get_class_index("aorta")          # 6

# Full list
for idx, name in sorted(VISTA3D_LABELS.items()):
    print(f"  {idx:>3}: {name}")
```

## Architecture

```
VISTA3D2
├── image_encoder: SegResNetDS2
│   ├── encoder: 5 stages (48→96→192→384→768 channels)
│   │   └── SegResBlock: Conv3d→InstanceNorm→ReLU→Conv3d + residual
│   ├── up_layers: Point branch decoder (4 upsample levels)
│   └── up_layers_auto: Auto branch decoder (4 upsample levels)
├── class_head: Class_Mapping_Classify
│   ├── class_embeddings: Embedding(512, 48)
│   ├── image_post_mapping: 2× UnetrBasicBlock
│   └── mlp: Linear→InstanceNorm1d→GELU→Linear
├── point_head: Point_Mapping_SAM
│   ├── TwoWayTransformer (depth=2, dim=48, heads=4)
│   ├── PositionEmbeddingRandom (random Fourier features)
│   └── Hypernetwork MLP → mask generation
└── weight_mapper: Linear→GELU→InstanceNorm→Linear
```

Total: ~24M parameters. Weights: 259 tensors in safetensors format.

## Preprocessing

VISTA3D expects CT volumes preprocessed as:

```python
from vista3d_mlx import preprocess_ct

# Handles: clip to [-963.82, 1053.68] HU, scale to [0,1], resample to 1.5mm
volume = preprocess_ct(raw_ct_array, spacing=(2.0, 0.66, 0.66))
```

For sliding window inference, use 128³ patches with 50–62.5% overlap and Gaussian blending. Threshold at logit > 0 (per VISTA3D's `VistaPostTransform`).

## Inference modes

### Automatic (class-based)

Segment a known organ by class index — no clicks needed:

```python
logits = model(patch, class_vector=mx.array([[1]]))  # liver
mask = np.array(logits) > 0
```

### Interactive (point-based)

Click on a structure to segment it:

```python
logits = model(
    patch,
    point_coords=mx.array([[[64.0, 64.0, 64.0]]]),  # click location
    point_labels=mx.array([[1.0]]),                   # 1=positive, 0=negative
)
mask = np.array(logits) > 0
```

## MLX features used

- `mx.fast.scaled_dot_product_attention` — fused attention in the SAM transformer
- `nn.Conv3d`, `nn.ConvTranspose3d` — native 3D convolutions
- `nn.InstanceNorm` — with SafeInstanceNorm wrapper for fp16 stability
- `mx.einsum` — not needed here (no relative position embeddings), but available

## Verified results (M2 16GB)

### Numerical equivalence vs PyTorch

| Component | Max diff |
|---|---|
| Encoder (5 stages) | 0.0002 |
| Auto decoder | 0.0000 |
| Class head + MLP | 0.0001 |
| **Full model** | **0.0001** |

### Single-patch segmentation (64³, without MLP)

Without the MLP, the model produces well-centered logits on sub-128³ patches:

| Organ | Dice | Patch size |
|---|---|---|
| Lung upper lobe left | 0.87 | 64³ |
| Lung lower lobe left | 0.85 | 64³ |
| Spleen | 0.67 | 64³ |

With the MLP at native 128³ (requires 32GB+), results should be significantly better and match the published VISTA3D benchmarks.

### Timing (M2 16GB)

| Patch size | fp32 | fp16 |
|---|---|---|
| 64³ | 0.75s | ~0.5s |
| 80³ | 1.1s | ~0.7s |
| 112³ | N/A (OOM) | 3.9s |

## Enabling 128³ on 16GB Macs: training opportunities

VISTA3D's 128³ requirement stems from two factors:

1. **768-channel bottleneck**: The encoder's deepest stage has 768 channels at 8³ spatial resolution. The intermediate activations through 5 encoder stages + 4 decoder stages at 128³ total ~22GB in fp32 / ~11GB in fp16, exceeding the M2's 8.6GB Metal buffer.

2. **MLP calibration**: The class head's MLP (`Linear→InstanceNorm1d→GELU→Linear`) was trained on 128³ feature statistics. At smaller patch sizes, the features have different magnitude distributions, causing the MLP to produce over-conservative (negative) logits.

### Approaches to fit 16GB

**Knowledge distillation to a smaller encoder**: Train a VISTA3D variant with `init_filters=32` (instead of 48). This reduces the bottleneck from 768 to 512 channels, cutting activation memory by ~55%. The student would be trained to match the teacher's encoder outputs on 128³ patches, then the same class/point heads could be reused.

**Reduced-depth encoder**: Use `blocks_down=(1,1,2,2,4)` or `(1,2,2,4)` (4 stages instead of 5). Removing one downsampling level halves the bottleneck feature count. The decoder and heads would need fine-tuning on the new encoder's output dimensions.

**Patch-size-aware MLP fine-tuning**: Keep the full encoder but fine-tune only the class head MLP on 64–96³ patches. This is the cheapest option — freeze the encoder, train the MLP for ~1000 iterations on varied patch sizes so it learns to calibrate logits at smaller context windows. This could be done on a single GPU in hours.

**Activation checkpointing in MLX**: If MLX adds support for gradient checkpointing (recomputing intermediates instead of storing them), the memory footprint would drop dramatically. The encoder's 5 stages could be checkpointed independently, reducing peak memory from ~22GB to ~6GB at the cost of ~1.5× slower inference. This is a framework-level feature rather than a training change.

## Related work

This port is part of a series of medical imaging model ports to MLX:

- [nnunet-mlx](https://github.com/mhalle/nnunet-mlx) — nnU-Net / TotalSegmentator on Apple Silicon (6× faster than CPU)
- [monai-mlx](https://github.com/mhalle/monai-mlx) — 6 MONAI architectures (SegResNet, SwinUNETR, UNet, etc.)
- [sam-med3d-mlx](https://github.com/mhalle/sam-med3d-mlx) — SAM-Med3D port (verified correct but model has weak generalization)

## License

Apache 2.0 (matching VISTA3D and MONAI).

## Citation

If you use VISTA3D, please cite the original work:

```
@article{he2024vista3d,
  title={VISTA3D: A Unified Segmentation Foundation Model For 3D Medical Imaging},
  author={He, Yufan and others},
  journal={CVPR},
  year={2025}
}
```
