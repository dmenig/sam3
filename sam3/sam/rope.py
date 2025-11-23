# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
Adapted from:
1. https://github.com/meta-llama/codellama/blob/main/llama/model.py
2. https://github.com/naver-ai/rope-vit
3. https://github.com/lucidrains/rotary-embedding-torch
"""

from typing import Optional

import torch
from einops import rearrange, repeat
from torch import broadcast_tensors, nn


def init_t_xy(end_x: int, end_y: int, scale: float = 1.0, offset: int = 0, device=None):
    # Use float for end_x to ensure broadcasting works if it's a tensor
    # t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    
    # Robust dynamic arange generation
    # If end_x/end_y are tensors, we rely on PyTorch tracing to handle arange(tensor)
    t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    
    t_x = (t % end_x).float()
    # t_y = torch.div(t, end_x, rounding_mode="floor").float()
    t_y = (t // end_x).float() # Use operator for simpler graph
    return t_x * scale + offset, t_y * scale + offset


def compute_axial_cis(
    dim: int,
    end_x: int,
    end_y: int,
    theta: float = 10000.0,
    scale_pos: float = 1.0,
    offset: int = 0,
    device=None,
):
    freqs_x = 1.0 / (
        theta ** (torch.arange(0, dim, 4, device=device)[: (dim // 4)].float() / dim)
    )
    freqs_y = 1.0 / (
        theta ** (torch.arange(0, dim, 4, device=device)[: (dim // 4)].float() / dim)
    )

    t_x, t_y = init_t_xy(end_x, end_y, scale_pos, offset, device=device)
    
    # Replace torch.outer with explicit broadcast multiply for better ONNX/TRT support
    # freqs_x = torch.outer(t_x, freqs_x)
    # freqs_y = torch.outer(t_y, freqs_y)
    
    # t_x: [L], freqs_x: [D/4]
    # want: [L, D/4]
    freqs_x = t_x.unsqueeze(-1) * freqs_x.unsqueeze(0)
    freqs_y = t_y.unsqueeze(-1) * freqs_y.unsqueeze(0)
    
    # Return as (real, imag) tuple
    cis_x_real = freqs_x.cos()
    cis_x_imag = freqs_x.sin()
    cis_y_real = freqs_y.cos()
    cis_y_imag = freqs_y.sin()
    
    # Concatenate along last dim (which matches dim//2 of original)
    cis_real = torch.cat([cis_x_real, cis_y_real], dim=-1)
    cis_imag = torch.cat([cis_x_imag, cis_y_imag], dim=-1)
    
    return cis_real, cis_imag


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    # No assertions on shape - TensorRT handles dynamic slicing properly
    # The slicing in transformer.py ensures freqs_cis and x have matching shapes
    
    # Prepend singleton dimensions to match x's dimensionality
    # freqs_cis matches the last 2 dims of x, so prepend (ndim - 2) singleton dims
    out = freqs_cis
    for _ in range(ndim - 2):
        out = out.unsqueeze(0)
    return out


def apply_rotary_enc(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    repeat_freqs_k: bool = False,
    freqs_cis_k: Optional[torch.Tensor] = None,
):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = (
        torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
        if xk.shape[-2] != 0
        else None
    )
    freqs_cis_q = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis_q).flatten(3)
    if xk_ is None:
        # no keys to rotate, due to dropout
        return xq_out.type_as(xq).to(xq.device), xk
    
    # Determine k frequencies
    if repeat_freqs_k:
        # repeat freqs along seq_len dim to match k seq_len
        r = xk_.shape[-2] // xq_.shape[-2]
        freqs_cis_k_final = freqs_cis_q.repeat(*([1] * (freqs_cis_q.ndim - 2)), r, 1)
    elif freqs_cis_k is not None:
        # Use provided k frequencies
        freqs_cis_k_final = reshape_for_broadcast(freqs_cis_k, xk_)
    else:
        # Fallback: use q frequencies for k
        freqs_cis_k_final = freqs_cis_q

    xk_out = torch.view_as_real(xk_ * freqs_cis_k_final).flatten(3)
    return xq_out.type_as(xq).to(xq.device), xk_out.type_as(xk).to(xk.device)


def complex_mult(xq_real, xq_imag, freqs_cis_real, freqs_cis_imag):
    # Compute the real part of the product
    real_part = xq_real * freqs_cis_real - xq_imag * freqs_cis_imag
    # Compute the imaginary part of the product
    imag_part = xq_real * freqs_cis_imag + xq_imag * freqs_cis_real
    # Stack the real and imaginary parts along the last dimension
    return torch.stack([real_part, imag_part], dim=-1)


def apply_rotary_enc_real(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis_real: torch.Tensor,
    freqs_cis_imag: torch.Tensor,
    repeat_freqs_k: bool = False,
    freqs_cis_real_k: Optional[torch.Tensor] = None,
    freqs_cis_imag_k: Optional[torch.Tensor] = None,
):
    assert xk is not None
    # assert xk.shape[-2] != 0

    # Use strided slicing instead of reshape/unbind to be TRT friendly
    # Equivalent to: xq.reshape(..., -1, 2).unbind(-1)
    xq_real = xq[..., 0::2]
    xq_imag = xq[..., 1::2]
    
    xk_real = xk[..., 0::2]
    xk_imag = xk[..., 1::2]

    freqs_cis_real_q = reshape_for_broadcast(freqs_cis_real, xq_real)
    freqs_cis_imag_q = reshape_for_broadcast(freqs_cis_imag, xq_imag)
    
    # Always compute k frequencies separately to handle variable shapes
    # If k and q have the same shape, this is redundant but safe for TensorRT
    if freqs_cis_real_k is None or freqs_cis_imag_k is None:
        # Fallback: use q frequencies for k (when shapes match)
        freqs_cis_real_k_final = freqs_cis_real_q
        freqs_cis_imag_k_final = freqs_cis_imag_q
    elif repeat_freqs_k:
        # Repeat q frequencies to match k length (cross-attention to memories)
        r = xk_real.shape[-2] // xq_real.shape[-2]
        ndim = xq_real.ndim
        freqs_cis_real_k_final = freqs_cis_real_q.repeat(*([1] * (ndim - 2)), r, 1)
        freqs_cis_imag_k_final = freqs_cis_imag_q.repeat(*([1] * (ndim - 2)), r, 1)
    else:
        # Use separate k frequencies (normal case for different shapes)
        freqs_cis_real_k_final = reshape_for_broadcast(freqs_cis_real_k, xk_real)
        freqs_cis_imag_k_final = reshape_for_broadcast(freqs_cis_imag_k, xk_imag)

    # Inlined complex mult to avoid extra function overhead in graph
    xq_out_real = xq_real * freqs_cis_real_q - xq_imag * freqs_cis_imag_q
    xq_out_imag = xq_real * freqs_cis_imag_q + xq_imag * freqs_cis_real_q
    
    xk_out_real = xk_real * freqs_cis_real_k_final - xk_imag * freqs_cis_imag_k_final
    xk_out_imag = xk_real * freqs_cis_imag_k_final + xk_imag * freqs_cis_real_k_final

    # Re-interleave real and imag parts
    # stack last dim, then flatten
    xq_out = torch.stack([xq_out_real, xq_out_imag], dim=-1).flatten(-2)
    xk_out = torch.stack([xk_out_real, xk_out_imag], dim=-1).flatten(-2)

    return xq_out.type_as(xq).to(xq.device), xk_out.type_as(xk).to(xk.device)


# rotary embedding helper functions
def broadcat(tensors, dim=-1):
    broadcasted_tensors = broadcast_tensors(*tensors)
    return torch.cat(broadcasted_tensors, dim=dim)


def rotate_half(x: torch.Tensor):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


class VisionRotaryEmbeddingVE(nn.Module):
    def __init__(
        self,
        dim: int,
        seq_len: int,
        pt_seq_len: Optional[int] = None,
        theta: float = 10000.0,
        offset: int = 1,  # specific to VE
    ):
        super().__init__()

        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        scale = 1.0
        if pt_seq_len is not None:
            scale = pt_seq_len / seq_len

        # offset of +1 following VE - even though for the
        # attention op only differences matter
        t = torch.arange(seq_len) * scale + offset

        freqs = torch.einsum("..., f -> ... f", t, freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)

        freqs = broadcat((freqs[None, :, :], freqs[:, None, :]), dim=-1)
        freqs_cos = freqs.cos().view(-1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, freqs.shape[-1])

        self.register_buffer("freqs_cos", freqs_cos)
        self.register_buffer("freqs_sin", freqs_sin)

    def forward(self, t: torch.Tensor):
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin
