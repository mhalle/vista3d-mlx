"""VISTA3D weight loading, label map, and preprocessing for MLX."""

import re
from typing import Dict, Optional, Tuple

import mlx.core as mx
import numpy as np


# --- VISTA3D class label map (133 classes) ---

VISTA3D_LABELS = {
    0: "background", 1: "liver", 2: "kidney", 3: "spleen", 4: "pancreas",
    5: "right kidney", 6: "aorta", 7: "inferior vena cava",
    8: "right adrenal gland", 9: "left adrenal gland", 10: "gallbladder",
    11: "esophagus", 12: "stomach", 13: "duodenum", 14: "left kidney",
    15: "bladder", 16: "prostate or uterus", 17: "portal vein and splenic vein",
    18: "rectum", 19: "small bowel", 20: "lung", 21: "bone",
    22: "brain", 23: "lung tumor", 24: "pancreatic tumor",
    25: "hepatic vessel", 26: "hepatic tumor", 27: "colon cancer primaries",
    28: "left lung upper lobe", 29: "left lung lower lobe",
    30: "right lung upper lobe", 31: "right lung middle lobe",
    32: "right lung lower lobe",
    # Vertebrae and ribs (33-77)
    33: "vertebrae L5", 34: "vertebrae L4", 35: "vertebrae L3",
    36: "vertebrae L2", 37: "vertebrae L1", 38: "vertebrae T12",
    39: "vertebrae T11", 40: "vertebrae T10", 41: "vertebrae T9",
    42: "vertebrae T8", 43: "vertebrae T7", 44: "vertebrae T6",
    45: "vertebrae T5", 46: "vertebrae T4", 47: "vertebrae T3",
    48: "vertebrae T2", 49: "vertebrae T1", 50: "vertebrae C7",
    51: "vertebrae C6", 52: "vertebrae C5", 53: "vertebrae C4",
    54: "vertebrae C3", 55: "vertebrae C2", 56: "vertebrae C1",
    57: "trachea", 58: "heart myocardium", 59: "left heart atrium",
    60: "left heart ventricle", 61: "right heart atrium",
    62: "right heart ventricle", 63: "pulmonary artery",
    64: "brain stem", 65: "iliac artery left", 66: "iliac artery right",
    67: "iliac vena left", 68: "iliac vena right", 69: "hip left",
    70: "hip right", 71: "sacrum", 72: "face",
    73: "gluteus maximus left", 74: "gluteus maximus right",
    75: "gluteus medius left", 76: "gluteus medius right",
    77: "gluteus minimus left", 78: "gluteus minimus right",
    # Additional structures (79-132)
    79: "autochthon left", 80: "autochthon right",
    81: "iliopsoas left", 82: "iliopsoas right",
    83: "urinary bladder wall",
    # Ribs
    84: "rib left 1", 85: "rib left 2", 86: "rib left 3",
    87: "rib left 4", 88: "rib left 5", 89: "rib left 6",
    90: "rib left 7", 91: "rib left 8", 92: "rib left 9",
    93: "rib left 10", 94: "rib left 11", 95: "rib left 12",
    96: "rib right 1", 97: "rib right 2", 98: "rib right 3",
    99: "rib right 4", 100: "rib right 5", 101: "rib right 6",
    102: "rib right 7", 103: "rib right 8", 104: "rib right 9",
    105: "rib right 10", 106: "rib right 11", 107: "rib right 12",
    108: "spinal cord", 109: "spinal canal",
    # Additional organs
    110: "colon", 111: "thyroid gland",
    112: "humerus left", 113: "humerus right",
    114: "scapula left", 115: "scapula right",
    116: "clavicula left", 117: "clavicula right",
    118: "femur left", 119: "femur right",
    120: "celiac trunk", 121: "superior mesenteric artery",
    122: "inferior mesenteric artery",
    123: "common hepatic artery", 124: "hepatic artery proper",
    125: "airway",
    # Tumors
    126: "kidney mass", 127: "liver tumor", 128: "colon tumor",
    129: "kidney cyst left", 130: "kidney cyst right",
    131: "bone lesion", 132: "airway tumor",
}

VISTA3D_LABEL_BY_NAME = {v: k for k, v in VISTA3D_LABELS.items()}


def get_class_index(name: str) -> int:
    """Look up VISTA3D class index by organ name (case-insensitive, partial match)."""
    name_lower = name.lower()
    for label_name, idx in VISTA3D_LABEL_BY_NAME.items():
        if name_lower in label_name.lower():
            return idx
    raise ValueError(f"Unknown organ: {name}. Available: {list(VISTA3D_LABELS.values())[:20]}...")


# --- Preprocessing ---

def preprocess_ct(
    volume: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    target_spacing: float = 1.5,
) -> np.ndarray:
    """Preprocess a CT volume for VISTA3D inference.

    Args:
        volume: Raw CT volume in HU, shape (D, H, W).
        spacing: Voxel spacing in mm (D, H, W). If None, assumes isotropic.
        target_spacing: Resample to this spacing.

    Returns:
        Preprocessed volume scaled to [0, 1], resampled to target_spacing.
    """
    from scipy.ndimage import zoom

    # ScaleIntensityRange: VISTA3D training config
    a_min, a_max = -963.82, 1053.68
    vol = np.clip(volume.astype(np.float32), a_min, a_max)
    vol = (vol - a_min) / (a_max - a_min)  # -> [0, 1]

    # Resample to target spacing
    if spacing is not None:
        scale = np.array(spacing) / target_spacing
        vol = zoom(vol, scale, order=1)

    return vol


# --- Key remapping ---

def remap_vista3d_key(key: str) -> str:
    """Remap a PyTorch VISTA3D weight key to the MLX model key."""
    k = key
    if k.startswith("network."):
        k = k[len("network."):]

    # Decoder branches: insert up_layers. for list access
    k = re.sub(
        r'image_encoder\.(up_layers(?:_auto)?)\.([\d]+)\.(.*)',
        r'image_encoder.\1.up_layers.\2.\3',
        k
    )
    k = k.replace('.upsample.deconv.', '.upsample.')

    # Class head: unwrap MONAI UnetrBasicBlock nesting
    k = k.replace('.image_post_mapping.0.layer.conv1.conv.', '.image_post_mapping.0.conv1.')
    k = k.replace('.image_post_mapping.0.layer.conv2.conv.', '.image_post_mapping.0.conv2.')
    k = k.replace('.image_post_mapping.1.layer.conv1.conv.', '.image_post_mapping.1.conv1.')
    k = k.replace('.image_post_mapping.1.layer.conv2.conv.', '.image_post_mapping.1.conv2.')

    # Class head MLP: Sequential indices -> named attributes
    k = k.replace('class_head.mlp.0.', 'class_head.mlp_linear1.')
    k = k.replace('class_head.mlp.3.', 'class_head.mlp_linear2.')

    # Point head feat_downsample: Sequential indices
    k = k.replace('point_head.feat_downsample.0.', 'point_head.feat_downsample_conv1.')
    k = k.replace('point_head.feat_downsample.1.', 'point_head.feat_downsample_norm1.')
    k = k.replace('point_head.feat_downsample.3.', 'point_head.feat_downsample_conv2.')
    k = k.replace('point_head.feat_downsample.4.', 'point_head.feat_downsample_norm2.')

    # Point head output_upscaling: Sequential indices
    k = k.replace('point_head.output_upscaling.0.', 'point_head.output_upscaling_conv1.')
    k = k.replace('point_head.output_upscaling.1.', 'point_head.output_upscaling_norm1.')
    k = k.replace('point_head.output_upscaling.3.', 'point_head.output_upscaling_conv2.')

    # Transformer MLP: linear1/2 -> lin1/2
    k = k.replace('.mlp.linear1.', '.mlp.lin1.')
    k = k.replace('.mlp.linear2.', '.mlp.lin2.')

    # Weight mapper: Sequential indices
    k = k.replace('weight_mapper.0.', '_weight_mapper_linear1.')
    k = k.replace('weight_mapper.2.', '_weight_mapper_norm.')
    k = k.replace('weight_mapper.3.', '_weight_mapper_linear2.')

    return k


def is_conv_transpose_weight(key: str) -> bool:
    """Check if a PyTorch key is a ConvTranspose3d weight."""
    return 'upsample.deconv.weight' in key or 'output_upscaling.0.weight' in key


# --- Model loading ---

def load_vista3d(safetensors_path: str, dtype: str = "float32"):
    """Load VISTA3D model from safetensors.

    Args:
        safetensors_path: Path to model.safetensors
        dtype: "float32" or "float16". fp16 halves memory; requires ~11GB for 128³.
               Safe InstanceNorm (fp32 internally) prevents NaN in fp16.

    Returns:
        VISTA3D2 model ready for inference.
    """
    from safetensors.numpy import load_file
    from .vista3d import SegResNetDS2, VISTA3D2
    from .vista3d_heads import Point_Mapping_SAM, Class_Mapping_Classify

    encoder = SegResNetDS2(
        in_channels=1, init_filters=48,
        blocks_down=(1, 2, 2, 4, 4),
        out_channels=48, dsdepth=1,
    )
    point_head = Point_Mapping_SAM(feature_size=48)
    class_head = Class_Mapping_Classify(n_classes=512, feature_size=48, use_mlp=True)
    model = VISTA3D2(encoder, class_head, point_head, feature_size=48)

    raw_weights = load_file(safetensors_path)
    target_dtype = mx.float16 if dtype == "float16" else mx.float32

    mlx_weights = {}
    for pt_key, arr in raw_weights.items():
        mlx_key = remap_vista3d_key(pt_key)

        if arr.ndim == 5:
            if is_conv_transpose_weight(pt_key):
                arr = arr.transpose(1, 2, 3, 4, 0)
            else:
                arr = arr.transpose(0, 2, 3, 4, 1)

        mlx_weights[mlx_key] = mx.array(arr.astype(np.float32)).astype(target_dtype)

    model.load_weights(list(mlx_weights.items()), strict=True)
    return model


def download_and_load(dtype: str = "float32"):
    """Download VISTA3D weights from HuggingFace and load.

    Args:
        dtype: "float32" (default) or "float16".
               128³ patches require fp16 and ≥32GB RAM.
               64-80³ patches work in fp32 on 16GB.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "nvidia/NV-Segment-CT",
        "vista3d_pretrained_model/model.safetensors",
    )
    return load_vista3d(path, dtype=dtype)
