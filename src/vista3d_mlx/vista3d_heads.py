"""VISTA3D point and class heads, ported to MLX."""

from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .vista3d_sam import TwoWayTransformer, PositionEmbeddingRandom, MLP
from .vista3d import UnetrResBlock, SafeInstanceNorm


class Point_Mapping_SAM(nn.Module):
    """Interactive segmentation head using SAM-style transformer."""

    def __init__(self, feature_size: int = 48, max_prompt: int = 32,
                 n_classes: int = 512, last_supported: int = 132):
        super().__init__()
        self.max_prompt = max_prompt
        self.last_supported = last_supported
        dim = feature_size

        # Feature downsampling
        self.feat_downsample_conv1 = nn.Conv3d(feature_size, feature_size, kernel_size=3, stride=2, padding=1)
        self.feat_downsample_norm1 = SafeInstanceNorm(feature_size)  # no affine in checkpoint
        self.feat_downsample_conv2 = nn.Conv3d(feature_size, dim, kernel_size=3, padding=1)
        self.feat_downsample_norm2 = SafeInstanceNorm(dim)  # no affine in checkpoint

        # Mask downsampling (for previous mask input)
        self.mask_downsample = nn.Conv3d(2, 2, kernel_size=3, stride=2, padding=1)

        # SAM transformer
        self.transformer = TwoWayTransformer(depth=2, embedding_dim=dim, mlp_dim=512, num_heads=4)

        # Position encoding
        self.pe_layer = PositionEmbeddingRandom(dim // 2)

        # Point embeddings
        self.point_embeddings = [nn.Embedding(1, dim), nn.Embedding(1, dim)]
        self.not_a_point_embed = nn.Embedding(1, dim)
        self.special_class_embed = nn.Embedding(1, dim)

        # Output tokens
        self.mask_tokens = nn.Embedding(1, dim)

        # Output upscaling
        self.output_upscaling_conv1 = nn.ConvTranspose3d(dim, dim, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.output_upscaling_norm1 = SafeInstanceNorm(dim)  # no affine in checkpoint
        self.output_upscaling_conv2 = nn.Conv3d(dim, dim, kernel_size=3, padding=1)

        # Hypernetwork MLP
        self.output_hypernetworks_mlps = MLP(dim, dim, dim, 3)

        # Class embeddings
        self.class_embeddings = nn.Embedding(n_classes, feature_size)
        self.zeroshot_embed = nn.Embedding(1, dim)
        self.supported_embed = nn.Embedding(1, dim)

    def __call__(self, out: mx.array, point_coords: mx.array, point_labels: mx.array,
                 class_vector: Optional[mx.array] = None) -> mx.array:
        """
        Args:
            out: (1, D, H, W, C) bottleneck features, channels-last
            point_coords: (B, N, 3) point coordinates in patch voxel space
            point_labels: (B, N) labels: -1=pad, 0=neg, 1=pos, 2=neg+special, 3=pos+special
            class_vector: (B, 1) optional class indices
        Returns:
            masks: (B, 1, D', H', W') segmentation logits
        """
        # Downsample features
        out_low = self.feat_downsample_conv1(out)
        out_low = nn.gelu(self.feat_downsample_norm1(out_low))
        out_low = self.feat_downsample_conv2(out_low)
        out_low = self.feat_downsample_norm2(out_low)
        # out_low: (1, D/2, H/2, W/2, dim) channels-last

        out_shape = tuple(int(s) for s in out.shape[1:4])  # (D, H, W)

        # Embed points
        points = point_coords + 0.5
        point_embedding = self.pe_layer.forward_with_coords(points, out_shape)
        # (B, N, dim)

        # Add label embeddings using masking
        neg1_mask = (point_labels == -1)[:, :, None]
        zero_mask = (point_labels == 0)[:, :, None]
        one_mask = (point_labels == 1)[:, :, None]
        two_mask = (point_labels == 2)[:, :, None]
        three_mask = (point_labels == 3)[:, :, None]

        not_pt = self.not_a_point_embed(mx.zeros((1,), dtype=mx.int32))[0]
        neg_emb = self.point_embeddings[0](mx.zeros((1,), dtype=mx.int32))[0]
        pos_emb = self.point_embeddings[1](mx.zeros((1,), dtype=mx.int32))[0]
        spec_emb = self.special_class_embed(mx.zeros((1,), dtype=mx.int32))[0]

        point_embedding = mx.where(neg1_mask, not_pt, point_embedding)
        point_embedding = point_embedding + mx.where(zero_mask, neg_emb, mx.zeros_like(neg_emb))
        point_embedding = point_embedding + mx.where(one_mask, pos_emb, mx.zeros_like(pos_emb))
        point_embedding = point_embedding + mx.where(two_mask, neg_emb + spec_emb, mx.zeros_like(neg_emb))
        point_embedding = point_embedding + mx.where(three_mask, pos_emb + spec_emb, mx.zeros_like(pos_emb))

        # Output tokens
        mask_tok = self.mask_tokens(mx.zeros((1,), dtype=mx.int32))  # (1, dim)
        output_tokens = mx.broadcast_to(mask_tok, (point_embedding.shape[0], 1, mask_tok.shape[-1]))

        # Class indicator token
        if class_vector is None:
            class_tok = self.supported_embed(mx.zeros((1,), dtype=mx.int32))
            class_tok = mx.broadcast_to(class_tok, (point_embedding.shape[0], 1, class_tok.shape[-1]))
        else:
            class_toks = []
            for i in range(class_vector.shape[0]):
                cv = int(class_vector[i, 0])
                if cv > self.last_supported:
                    class_toks.append(self.zeroshot_embed(mx.zeros((1,), dtype=mx.int32)))
                else:
                    class_toks.append(self.supported_embed(mx.zeros((1,), dtype=mx.int32)))
            class_tok = mx.stack(class_toks, axis=0)

        tokens_all = mx.concatenate([output_tokens, point_embedding, class_tok], axis=1)

        # Run transformer in batches
        low_shape = tuple(int(s) for s in out_low.shape[1:4])
        pe = self.pe_layer(low_shape)  # (C, H, W, D)
        pe = pe.transpose(1, 2, 3, 0)[None]  # (1, H, W, D, C)

        masks_list = []
        B = tokens_all.shape[0]
        for i in range(0, B, self.max_prompt):
            end = min(i + self.max_prompt, B)
            tokens = tokens_all[i:end]
            n = tokens.shape[0]

            src = mx.broadcast_to(out_low, (n,) + out_low.shape[1:])
            pos_src = mx.broadcast_to(pe, (n,) + pe.shape[1:])

            hs, src_out = self.transformer(src, pos_src, tokens)

            mask_tokens_out = hs[:, :1, :]  # (n, 1, dim)
            hyper_in = self.output_hypernetworks_mlps(mask_tokens_out)

            # Reshape src back to spatial
            c = out_low.shape[-1]
            src_spatial = src_out.reshape(n, *low_shape, c)

            # Upscale
            up = self.output_upscaling_conv1(src_spatial)
            # Handle output_padding: crop to expected size
            expected = tuple(s * 2 for s in low_shape)
            up = up[:, :expected[0], :expected[1], :expected[2], :]
            up = nn.gelu(self.output_upscaling_norm1(up))
            up = self.output_upscaling_conv2(up)  # (n, D', H', W', dim)

            up_shape = tuple(int(s) for s in up.shape[1:4])
            up_c = up.shape[-1]
            up_flat = up.reshape(n, -1, up_c)  # (n, D'*H'*W', dim)

            # Mask generation: (n, 1, dim) @ (n, dim, D'*H'*W') -> (n, 1, D'*H'*W')
            mask = hyper_in @ up_flat.transpose(0, 2, 1)
            mask = mask.reshape(n, 1, *up_shape)
            masks_list.append(mask)

        masks = mx.concatenate(masks_list, axis=0)
        return masks


def _instance_norm_1d(x: mx.array, eps: float = 1e-5) -> mx.array:
    """InstanceNorm1d(1): normalize (B, 1, L) over the L dimension."""
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.var(x, axis=-1, keepdims=True)
    return (x - mean) / mx.sqrt(var + eps)


class Class_Mapping_Classify(nn.Module):
    """Automatic segmentation head using class embeddings."""

    def __init__(self, n_classes: int = 512, feature_size: int = 48, use_mlp: bool = False):
        super().__init__()
        self.use_mlp = use_mlp
        self.class_embeddings = nn.Embedding(n_classes, feature_size)

        if use_mlp:
            self.mlp_linear1 = nn.Linear(feature_size, feature_size)
            self.mlp_linear2 = nn.Linear(feature_size, feature_size)

        # image_post_mapping: 2x UnetrBasicBlock
        self.image_post_mapping = [
            UnetrResBlock(feature_size),
            UnetrResBlock(feature_size),
        ]

    def __call__(self, src: mx.array, class_vector: mx.array):
        """
        Args:
            src: (B, D, H, W, C) decoder features, channels-last
            class_vector: (B, 1) class indices
        Returns:
            masks: (B, 1, D, H, W) logits
        """
        # Post-process features
        for block in self.image_post_mapping:
            src = block(src)

        # Class embedding lookup
        class_embedding = self.class_embeddings(class_vector.astype(mx.int32))  # (B, 1, C)

        if self.use_mlp:
            class_embedding = self.mlp_linear1(class_embedding)
            class_embedding = _instance_norm_1d(class_embedding)
            class_embedding = nn.gelu(class_embedding)
            class_embedding = self.mlp_linear2(class_embedding)

        # Dot product: class_embedding @ src for each batch
        b = src.shape[0]
        spatial = src.shape[1:4]
        c = src.shape[-1]

        masks = []
        for i in range(b):
            # (1, C) @ (C, D*H*W) -> (1, D*H*W)
            src_flat = src[i].reshape(-1, c).transpose(1, 0)  # (C, D*H*W)
            ce = class_embedding[i]  # (1, C)
            mask = ce @ src_flat  # (1, D*H*W)
            mask = mask.reshape(1, *spatial)
            masks.append(mask)

        return mx.stack(masks, axis=0)  # (B, 1, D, H, W)
