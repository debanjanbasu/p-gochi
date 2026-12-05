"""NVFP4 encoder, byte-compatible with the source checkpoint's expert format.

Layout (verified against thinkingmachines/Inkling-2-Mini and transformers'
Inkling2LoopDequantizeExperts):

  codes : U8 [rows, cols/2]   two E2M1 codes per byte, even element in the
                              LOW nibble, odd in the HIGH nibble
  scale : F8_E4M3 [rows, cols/16]  one E4M3 block scale per 16 values
  amax  : F32 [1]              per-matrix abs max of the true weight
  denom : F32 [1]              outer scale denominator (2688.0 in the source)

Decode:  W = fp4_code * block_scale * (amax / denom)

We quantize so that max|fp4 * block_scale| == denom exactly, i.e.
  block_scale = (amax_block / 6) * (denom / amax)
which makes the stored amax the true abs max after decoding.
"""
from __future__ import annotations

import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                    dtype=torch.float32)
DENOM = 2688.0
BLOCK = 16


def _snap(x: torch.Tensor) -> torch.Tensor:
    """Snap to the E2M1 grid, keeping the sign."""
    mag = x.abs()
    best = torch.zeros_like(mag)
    bd = torch.full_like(mag, float("inf"))
    for v in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        d = (mag - v).abs()
        m = d < bd
        best = torch.where(m, torch.full_like(best, v), best)
        bd = torch.where(m, d, bd)
    return torch.sign(x) * best


def encode_nvfp4(w: torch.Tensor, denom: float = DENOM,
                 amax: float | None = None) -> dict[str, torch.Tensor]:
    """Encode a 2-D float matrix as NVFP4. Returns codes/scale/amax/denom.

    ``amax`` overrides the whole-matrix abs-max.  Callers that encode a
    matrix in row chunks MUST pass the matrix's global amax here: the
    stored scale carries the factor ``denom/amax``, so chunks encoded
    with their own local amax decode at the wrong magnitude when the
    per-tensor amax that is stored is a different value.
    """
    w = w.to(torch.float32)
    rows, cols = w.shape
    rows_orig, cols_orig = rows, cols
    pad = (-cols) % (BLOCK * 2)
    if pad:
        w = torch.cat([w, torch.zeros(rows, pad, device=w.device)], dim=1)
        cols += pad
    amax = float(w.abs().max()) if amax is None else float(amax)
    blocks = w.reshape(rows, cols // BLOCK, BLOCK)
    blk_amax = blocks.abs().amax(dim=-1)                      # [rows, cols/16]
    # true per-block scale, then the stored scale carries the global factor
    true_scale = (blk_amax / 6.0).clamp_min(1e-12)
    stored = (true_scale * (denom / max(amax, 1e-12))).to(torch.float8_e4m3fn)
    stored_f = stored.float()
    q = _snap(blocks / (true_scale.unsqueeze(-1)))
    idx = torch.zeros_like(q, dtype=torch.long)
    for i, v in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)):
        idx = torch.where(q.abs() == v, torch.full_like(idx, i), idx)
    sign = (q < 0).to(torch.long) * 8
    codes = (sign + idx).to(torch.uint8).reshape(rows, cols // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()  # low nibble first
    return {
        "weight": packed,                                          # U8 [rows, cols/2]
        "weight_scale": stored,                                    # F8_E4M3 [rows, cols/16]
        "weight_amax": torch.tensor([amax], dtype=torch.float32),  # F32 [1]
        "weight_outer_scale_denominator": torch.tensor([denom], dtype=torch.float32),
        "true_cols": torch.tensor([rows_orig, cols_orig], dtype=torch.long),
    }


def decode_nvfp4(packed: torch.Tensor, scale: torch.Tensor,
                 amax: torch.Tensor, denom: float) -> torch.Tensor:
    """Inverse of encode_nvfp4 (for verification)."""
    rows, half = packed.shape
    cols = half * 2
    nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(rows, cols)  # 0..15
    vals = E2M1[nib.long()]
    sc = scale.float().repeat_interleave(BLOCK, dim=-1)          # [rows, cols]
    g = (amax.float().reshape(-1)[0] / denom)
    return vals * sc * g
