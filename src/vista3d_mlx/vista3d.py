"""VISTA3D model for MLX: automatic + interactive 3D segmentation.

Architecture: SegResNetDS2 encoder with dual decoders (point + auto branches),
Point_Mapping_SAM for interactive segmentation, Class_Mapping_Classify for automatic.
"""

from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


# --- Safe InstanceNorm (fp16-compatible) ---

class SafeInstanceNorm(nn.InstanceNorm):
    """InstanceNorm that casts to fp32 internally when input is fp16.
    Prevents NaN from variance computation in half precision."""

    def __call__(self, x: mx.array) -> mx.array:
        if x.dtype == mx.float16:
            return super().__call__(x.astype(mx.float32)).astype(mx.float16)
        return super().__call__(x)


# --- Building blocks ---

class SegResBlock(nn.Module):
    """Pre-activation residual block: Norm→Act→Conv→Norm→Act→Conv + skip."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = SafeInstanceNorm(channels, affine=True)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = SafeInstanceNorm(channels, affine=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        x = self.conv1(nn.relu(self.norm1(x)))
        x = self.conv2(nn.relu(self.norm2(x)))
        return x + identity


class UnetrBasicBlock(nn.Module):
    """Basic residual block used in VISTA3D's class head (Conv→Norm→Act→Conv + skip)."""

    def __init__(self, channels: int):
        super().__init__()
        self.layer = UnetrResBlock(channels)

    def __call__(self, x: mx.array) -> mx.array:
        return self.layer(x)


class UnetrResBlock(nn.Module):
    """Residual block matching MONAI UnetResBlock: conv→norm→leaky_relu→conv→norm+skip→leaky_relu."""

    def __init__(self, channels: int, affine_norm: bool = False):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = SafeInstanceNorm(channels, affine=affine_norm)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = SafeInstanceNorm(channels, affine=affine_norm)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        x = nn.leaky_relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return nn.leaky_relu(x + identity)


# --- Encoder ---

class SegResEncoder(nn.Module):
    """5-stage encoder with residual blocks and strided-conv downsampling."""

    def __init__(self, in_channels: int = 1, init_filters: int = 48,
                 blocks_down: Tuple[int, ...] = (1, 2, 2, 4, 4)):
        super().__init__()
        self.conv_init = nn.Conv3d(in_channels, init_filters, kernel_size=3, padding=1, bias=False)

        self.layers = []
        filters = init_filters
        for i, n_blocks in enumerate(blocks_down):
            blocks = [SegResBlock(filters) for _ in range(n_blocks)]
            if i < len(blocks_down) - 1:
                downsample = nn.Conv3d(filters, filters * 2, kernel_size=3, stride=2, padding=1, bias=False)
            else:
                downsample = None  # no downsample at last stage
            self.layers.append({"blocks": blocks, "downsample": downsample})
            if i < len(blocks_down) - 1:
                filters *= 2

    def __call__(self, x: mx.array) -> List[mx.array]:
        x = self.conv_init(x)
        outputs = []
        for level in self.layers:
            for blk in level["blocks"]:
                x = blk(x)
            outputs.append(x)
            if level["downsample"] is not None:
                x = level["downsample"](x)
        return outputs


# --- Decoder branch ---

class DecoderBranch(nn.Module):
    """Upsampling decoder with skip connections (3 levels)."""

    def __init__(self, channels_list: List[int], out_channels: int = 48, dsdepth: int = 1):
        """channels_list: channels at each decoder level from bottom to top, e.g. [384, 192, 96]."""
        super().__init__()
        self.up_layers = []
        for i, ch in enumerate(channels_list):
            upsample = nn.ConvTranspose3d(ch * 2, ch, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False)
            blocks = [SegResBlock(ch)]
            # Deep supervision head at appropriate levels
            if len(channels_list) - i <= dsdepth:
                head = nn.Conv3d(ch, out_channels, kernel_size=1, bias=True)
            else:
                head = None
            self.up_layers.append({"upsample": upsample, "blocks": blocks, "head": head})

    def __call__(self, x: mx.array, x_down: List[mx.array]) -> mx.array:
        """x: bottleneck features, x_down: skip connections (reversed, top-down)."""
        outputs = []
        for i, level in enumerate(self.up_layers):
            x = level["upsample"](x)
            x = x + x_down[i]
            for blk in level["blocks"]:
                x = blk(x)
            if level["head"] is not None:
                outputs.append(level["head"](x))
        if outputs:
            outputs.reverse()
            return outputs[0]  # return finest level in eval mode
        return x


# --- SegResNetDS2 ---

class SegResNetDS2(nn.Module):
    """SegResNet with dual decoders for VISTA3D."""

    def __init__(self, in_channels: int = 1, init_filters: int = 48,
                 blocks_down: Tuple[int, ...] = (1, 2, 2, 4, 4),
                 out_channels: int = 48, dsdepth: int = 1):
        super().__init__()
        self.encoder = SegResEncoder(in_channels, init_filters, blocks_down)

        # Decoder channels: reversed from encoder (excluding bottleneck)
        n_up = len(blocks_down) - 1
        channels = [init_filters * 2**i for i in range(n_up)]
        channels.reverse()  # [384, 192, 96] for init_filters=48, 4 up levels

        self.up_layers = DecoderBranch(channels, out_channels, dsdepth)
        self.up_layers_auto = DecoderBranch(channels, out_channels, dsdepth)

    def __call__(self, x: mx.array, with_point: bool = True, with_label: bool = True):
        x_down = self.encoder(x)

        # Reverse: [stage0, stage1, stage2, stage3, stage4] -> [stage4, stage3, ...]
        x_down_rev = list(reversed(x_down))
        bottleneck = x_down_rev[0]  # stage4 (768 channels)
        skips = x_down_rev[1:]      # [stage3, stage2, stage1, stage0]

        # Skips for decoder: stages 3,2,1 (skip stage0 — decoder only goes up 3 levels)
        decoder_skips = skips[:len(self.up_layers.up_layers)]

        point_out = self.up_layers(bottleneck, decoder_skips) if with_point else None
        auto_out = self.up_layers_auto(bottleneck, decoder_skips) if with_label else None

        return point_out, auto_out, bottleneck, x_down


# --- VISTA3D2 top-level model ---

class VISTA3D2(nn.Module):
    """VISTA3D: dual-branch (automatic + interactive) 3D segmentation."""

    def __init__(self, image_encoder: SegResNetDS2, class_head, point_head, feature_size: int = 48):
        super().__init__()
        self.image_encoder = image_encoder
        self.class_head = class_head
        self.point_head = point_head
        # Weight mapper for combining branches
        self._weight_mapper_linear1 = nn.Linear(feature_size, 4 * feature_size)
        self._weight_mapper_norm = SafeInstanceNorm(4 * feature_size)
        self._weight_mapper_linear2 = nn.Linear(4 * feature_size, 1)

    def weight_mapper(self, x: mx.array) -> mx.array:
        x = nn.gelu(self._weight_mapper_linear1(x))
        # InstanceNorm1d: normalize over the feature dimension
        x = self._weight_mapper_norm(x)
        x = self._weight_mapper_linear2(x)
        return x

    def __call__(
        self,
        input_images: mx.array,
        point_coords: Optional[mx.array] = None,
        point_labels: Optional[mx.array] = None,
        class_vector: Optional[mx.array] = None,
    ) -> mx.array:
        """
        Args:
            input_images: (B, D, H, W, 1) preprocessed CT volume patch, channels-last
            point_coords: (B, N, 3) point coordinates in patch space
            point_labels: (B, N) point labels (0=neg, 1=pos, -1=pad, 2/3=special)
            class_vector: (B, 1) class indices for automatic segmentation
        Returns:
            logits: (B, 1, D, H, W) segmentation logits
        """
        with_point = point_coords is not None
        with_label = class_vector is not None

        # Encode
        point_out, auto_out, bottleneck, x_down = self.image_encoder(
            input_images, with_point=with_point, with_label=with_label)

        # Interactive branch
        if with_point:
            point_logits = self.point_head(
                out=bottleneck,
                point_coords=point_coords,
                point_labels=point_labels,
                class_vector=class_vector,
            )
        else:
            point_logits = None

        # Automatic branch
        if with_label:
            auto_logits = self.class_head(auto_out, class_vector)
        else:
            auto_logits = None

        # Return appropriate output
        if point_logits is not None and auto_logits is not None:
            # Merge: use point logits (simpler merge for inference)
            return point_logits
        elif point_logits is not None:
            return point_logits
        elif auto_logits is not None:
            return auto_logits
        else:
            raise ValueError("At least one of point_coords or class_vector must be provided")
