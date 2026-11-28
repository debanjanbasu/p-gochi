"""Low-rank residual correction (SERQ / EoRA / QERA style, 2026 SOTA).

After any quantization Q(W), the error E = W - Q(W) is mostly low-rank for
neural weight matrices.  We store a rank-r SVD of E in BF16:

    E ~= U_r diag(s_r) V_r^T

Cost per matrix of shape [out, in] at rank r:  r*(out+in)*2 bytes (BF16).
For the expert matrices [2304,2304] at r=16 that is 2304*16*2*2 = 147 KB per
expert matrix, i.e. ~0.6 GB for all 6144 expert slices — cheap, and it
recovers most of the quantization loss.
"""
from __future__ import annotations

import torch


def encode_residual(err: torch.Tensor, rank: int) -> dict[str, torch.Tensor]:
    """Rank-r BF16 SVD of the error matrix ``err`` [out, in]."""
    e = err.to(torch.float32)
    r = min(rank, min(e.shape))
    u, s, vt = torch.linalg.svd(e, full_matrices=False)
    u_r = u[:, :r].to(torch.bfloat16)
    s_r = s[:r].to(torch.bfloat16)
    v_r = vt[:r, :].to(torch.bfloat16)
    return {"res_u": u_r, "res_s": s_r, "res_v": v_r, "res_rank": torch.tensor([r])}


def apply_residual(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Rebuild the residual correction from its factors."""
    u = parts["res_u"].to(torch.float32)
    s = parts["res_s"].to(torch.float32)
    v = parts["res_v"].to(torch.float32)
    return (u * s.unsqueeze(0)) @ v
