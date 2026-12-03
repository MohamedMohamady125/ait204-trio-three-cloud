"""Hand-written transformer building blocks.

Implements, from the equations up: scaled dot-product attention,
multi-head attention, sinusoidal positional encoding, and a full
pre-norm transformer encoder block (attention + MLP, each wrapped in
residual connections). No torch.nn.MultiheadAttention or
torch.nn.TransformerEncoderLayer anywhere in this module; those are
the benchmark opponents in train/benchmark.py.

All shapes are batch-first: (batch, seq_len, d_model).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def scaled_dot_product_attention(
    query: Tensor, key: Tensor, value: Tensor
) -> tuple[Tensor, Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Args:
        query: (..., seq_len_q, d_k)
        key:   (..., seq_len_k, d_k)
        value: (..., seq_len_k, d_v)

    Returns:
        output:  (..., seq_len_q, d_v), the attention-weighted values.
        weights: (..., seq_len_q, seq_len_k); each row along the last
            axis is a softmax distribution over the keys and sums to 1.
    """
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> Tensor:
    """The fixed sin/cos position table from "Attention Is All You
    Need": PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos.

    Returns:
        (seq_len, d_model) tensor; add it to the token embeddings to
        give an otherwise permutation-equivariant model a sense of
        order.
    """
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d_model, 2, dtype=torch.float32)
    angles = position / torch.pow(10000.0, i / d_model)
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles[:, : d_model // 2])
    return pe


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention built on the scaled dot-product above.

    Splits d_model into n_heads subspaces, attends in each
    independently, concatenates, and projects back to d_model.
    Keeps the last forward pass's attention weights on
    `self.last_weights` with shape (batch, n_heads, seq, seq) so the
    API can return heatmaps.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.last_weights: Tensor | None = None

    def _split(self, x: Tensor) -> Tensor:
        """(B, T, d_model) -> (B, n_heads, T, d_head)."""
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Self-attention over x: (B, T, d_model) -> (B, T, d_model)."""
        q, k, v = self._split(self.w_q(x)), self._split(self.w_k(x)), \
            self._split(self.w_v(x))
        out, weights = scaled_dot_product_attention(q, k, v)
        self.last_weights = weights.detach()
        b, _, t, _ = out.shape
        merged = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.w_o(merged)


class TransformerEncoderBlock(nn.Module):
    """One pre-norm transformer encoder block:

        x = x + MHA(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    Pre-norm (normalize before each sublayer) keeps gradients stable
    in deep stacks. The MLP expands to dim_ff with GELU and projects
    back.
    """

    def __init__(self, d_model: int, n_heads: int,
                 dim_ff: int | None = None) -> None:
        super().__init__()
        dim_ff = dim_ff or 4 * d_model
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, d_model) -> (B, T, d_model), same shape out as in."""
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
