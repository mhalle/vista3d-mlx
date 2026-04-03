"""SAM-style transformer components for VISTA3D, ported to MLX.

TwoWayTransformer, Attention, PositionEmbeddingRandom, MLP.
Adapted from VISTA3D's sam_blocks.py (which derives from Meta SAM).
"""

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class MLP(nn.Module):
    """Multi-layer perceptron with ReLU (except last layer)."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int, sigmoid_output: bool = False):
        super().__init__()
        self.num_layers = num_layers
        self.sigmoid_output = sigmoid_output
        h = [hidden_dim] * (num_layers - 1)
        self.layers = [
            nn.Linear(n, k)
            for n, k in zip([input_dim] + h, h + [output_dim])
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for i, layer in enumerate(self.layers):
            x = nn.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = mx.sigmoid(x)
        return x


class MLPBlock(nn.Module):
    """MLP block with configurable activation (default GELU)."""

    def __init__(self, embedding_dim: int, mlp_dim: int, act: str = "gelu"):
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self._act = act

    def __call__(self, x: mx.array) -> mx.array:
        x = self.lin1(x)
        x = nn.gelu(x) if self._act == "gelu" else nn.relu(x)
        return self.lin2(x)


class Attention(nn.Module):
    """Multi-head attention with optional embedding downsampling."""

    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1):
        super().__init__()
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        self.head_dim = self.internal_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def __call__(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        B = q.shape[0]
        q = q.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, -1, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(B, -1, self.internal_dim)
        return self.out_proj(out)


class TwoWayAttentionBlock(nn.Module):
    """Bidirectional attention block: sparse tokens <-> dense image."""

    def __init__(self, embedding_dim: int, num_heads: int, mlp_dim: int = 2048,
                 attention_downsample_rate: int = 2, skip_first_layer_pe: bool = False):
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.mlp = MLPBlock(embedding_dim, mlp_dim, act="relu")
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm4 = nn.LayerNorm(embedding_dim)

        self.skip_first_layer_pe = skip_first_layer_pe

    def __call__(self, queries, keys, query_pe, key_pe):
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


class TwoWayTransformer(nn.Module):
    """Two-way transformer for SAM-style mask prediction."""

    def __init__(self, depth: int, embedding_dim: int, num_heads: int,
                 mlp_dim: int, attention_downsample_rate: int = 2):
        super().__init__()
        self.layers = [
            TwoWayAttentionBlock(
                embedding_dim=embedding_dim, num_heads=num_heads,
                mlp_dim=mlp_dim, attention_downsample_rate=attention_downsample_rate,
                skip_first_layer_pe=(i == 0),
            )
            for i in range(depth)
        ]
        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def __call__(self, image_embedding, image_pe, point_embedding):
        # image_embedding: (B, D, H, W, C) channels-last
        B = image_embedding.shape[0]
        C = image_embedding.shape[-1]

        # Flatten spatial: (B, D*H*W, C)
        image_embedding = image_embedding.reshape(B, -1, C)
        image_pe = image_pe.reshape(B, -1, C)

        queries = point_embedding
        keys = image_embedding

        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, image_pe)

        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)

        return queries, keys


class PositionEmbeddingRandom(nn.Module):
    """Positional encoding using random spatial frequencies (SAM-style).

    Note: VISTA3D uses sin/cos (2x), producing dim = 2 * num_pos_feats.
    (SAM-Med3D uses sin/cos/sin (3x) — different!)
    """

    def __init__(self, num_pos_feats: int = 24, scale: Optional[float] = None):
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.positional_encoding_gaussian_matrix = scale * mx.random.normal((3, num_pos_feats))

    def _pe_encoding(self, coords: mx.array) -> mx.array:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return mx.concatenate([mx.sin(coords), mx.cos(coords)], axis=-1)

    def __call__(self, size: Tuple[int, int, int]) -> mx.array:
        """Generate dense PE for a grid. Returns (C, H, W, D)."""
        h, w, d = size
        grid = mx.ones((h, w, d))
        x_embed = mx.cumsum(grid, axis=0) - 0.5
        y_embed = mx.cumsum(grid, axis=1) - 0.5
        z_embed = mx.cumsum(grid, axis=2) - 0.5
        x_embed = x_embed / h
        y_embed = y_embed / w
        z_embed = z_embed / d
        pe = self._pe_encoding(mx.stack([x_embed, y_embed, z_embed], axis=-1))
        return pe.transpose(3, 0, 1, 2)  # (C, H, W, D)

    def forward_with_coords(self, coords_input: mx.array,
                            image_size: Tuple[int, int, int]) -> mx.array:
        """Encode unnormalized point coordinates. coords: (B, N, 3)."""
        coords = mx.array(coords_input)
        coords_0 = coords[:, :, 0:1] / image_size[0]
        coords_1 = coords[:, :, 1:2] / image_size[1]
        coords_2 = coords[:, :, 2:3] / image_size[2]
        coords = mx.concatenate([coords_0, coords_1, coords_2], axis=-1)
        return self._pe_encoding(coords)
