"""Unit tests for the hand-written transformer block."""

import torch

from src.transformer import (MultiHeadAttention, TransformerEncoderBlock,
                             scaled_dot_product_attention,
                             sinusoidal_positional_encoding)

B, T, D, H = 2, 12, 64, 4


def test_output_shape_matches_input_shape():
    torch.manual_seed(0)
    block = TransformerEncoderBlock(D, H)
    x = torch.randn(B, T, D)
    assert block(x).shape == x.shape


def test_attention_weights_sum_to_one():
    torch.manual_seed(0)
    q = torch.randn(B, T, 16)
    k = torch.randn(B, T, 16)
    v = torch.randn(B, T, 16)
    _, weights = scaled_dot_product_attention(q, k, v)
    sums = weights.sum(dim=-1)              # over keys
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    mha = MultiHeadAttention(D, H)
    mha(torch.randn(B, T, D))
    head_sums = mha.last_weights.sum(dim=-1)
    assert torch.allclose(head_sums, torch.ones_like(head_sums),
                          atol=1e-5)


def test_sqrt_d_scaling_controls_logit_variance():
    """The 1/sqrt(d_k) divisor exists because Var(q . k) = d_k for
    unit-variance q, k: unscaled logits have std ~sqrt(d_k) and
    saturate the softmax; scaled logits have std ~1."""
    torch.manual_seed(0)
    d_k = 256
    q = torch.randn(10_000, d_k)
    k = torch.randn(10_000, d_k)
    raw = (q * k).sum(-1)
    scaled = raw / d_k ** 0.5
    assert abs(raw.std().item() - d_k ** 0.5) < 2.0       # ~16 for d=256
    assert abs(scaled.std().item() - 1.0) < 0.1


def test_gradient_flows_end_to_end():
    torch.manual_seed(0)
    block = TransformerEncoderBlock(D, H)
    x = torch.randn(B, T, D, requires_grad=True)
    block(x).pow(2).mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"no gradient reached {name}"
        assert torch.isfinite(p.grad).all()


def test_permutation_equivariant_only_without_positional_encoding():
    torch.manual_seed(0)
    block = TransformerEncoderBlock(D, H).eval()
    x = torch.randn(1, T, D)
    perm = torch.randperm(T)

    with torch.no_grad():
        # no positional encoding: permuting the input permutes the
        # output identically (self-attention treats tokens as a set)
        out_then_perm = block(x)[:, perm, :]
        perm_then_out = block(x[:, perm, :])
        assert torch.allclose(out_then_perm, perm_then_out, atol=1e-5)

        # with positional encoding added, equivariance must break
        pe = sinusoidal_positional_encoding(T, D).unsqueeze(0)
        out_then_perm_pe = block(x + pe)[:, perm, :]
        perm_then_out_pe = block(x[:, perm, :] + pe)
        assert not torch.allclose(out_then_perm_pe, perm_then_out_pe,
                                  atol=1e-4)
