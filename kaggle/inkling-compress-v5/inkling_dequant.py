"""Decoders for the quantized MoE expert weights of thinkingmachines/Inkling-2-Mini.

The published checkpoint stores the routed-expert weights in two different
quantized formats (see ``hf_quant_config.json``, quant_method ``inkling2``):

  layers 0-19  NVFP4
    w13_weight  U8  [E, 2304, 1152]   two FP4 (E2M1) codes per byte
    w13_weight_scale F8_E4M3 [E, 2304, 144]  one scale per 16 values
    w13_weight_amax F32 [E]            per-expert abs-max
    w13_weight_outer_scale_denominator F32 [1] = 2688.0

    decoded = fp4_code * block_scale * (amax[e] / denominator)

    Verified: max|fp4*block_scale| over a whole expert == denominator exactly,
    and max|decoded| == amax[e] to float precision.

  layers 20-23  MXFP8
    w13_weight  F8_E4M3 [E, 2304, 2304]  directly convertible
    w13_weight_scale U8 [E, 2304, 72]   ue8m0 exponents, one per 32 values

    decoded = fp8_e4m3 * 2 ** (ue8m0 - 127)

The side tensors (scale / amax / outer_scale_denominator) are dequantization
partners, never weights: they must not be decomposed.
"""
from __future__ import annotations

import torch

# FP4 E2M1 code table (index = 4-bit code, code >> 3 = sign bit).
FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

# The NVFP4 outer scale denominator in this checkpoint.
NVFP4_DENOMINATOR = 2688.0

# MXFP8 ue8m0 exponent bias.
UE8M0_BIAS = 127


def _fp4_table(device, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(FP4_E2M1, device=device, dtype=dtype)


def decode_nvfp4_experts(codes_u8: torch.Tensor,
                         block_scale: torch.Tensor,
                         amax: torch.Tensor,
                         denominator: float = NVFP4_DENOMINATOR) -> torch.Tensor:
    """Decode NVFP4-packed expert weights.

    Args:
        codes_u8:    uint8 [E, rows, cols//2] - two FP4 codes per byte.
        block_scale: float8_e4m3 [E, rows, cols//16] - one scale per 16 values.
        amax:        float32 [E] - per-expert abs-max.
        denominator: the outer scale denominator (2688.0).

    Returns:
        float32 [E, rows, cols] with the decoded weights.
    """
    device = codes_u8.device
    e, rows, half = codes_u8.shape
    table = _fp4_table(device)

    # low nibble = first element of the byte, high nibble = second
    lo = table[(codes_u8 & 0x0F).long()]
    hi = table[(codes_u8 >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, rows, half * 2)

    scales = block_scale.to(torch.float32)
    # one scale per 16 values along the last dimension
    scales = scales.repeat_interleave(16, dim=-1)[..., : vals.shape[-1]]

    global_scale = (amax.to(torch.float32) / denominator).reshape(e, 1, 1)
    return vals * scales * global_scale


def decode_nvfp4_experts_batched(codes_u8: torch.Tensor,
                                 block_scale: torch.Tensor,
                                 amax: torch.Tensor,
                                 denominator: float = NVFP4_DENOMINATOR,
                                 batch: int = 8) -> torch.Tensor:
    """Decode NVFP4-packed expert weights in bounded-memory batches.

    `decode_nvfp4_experts` materializes the whole bank at once: for
    Inkling-2-Mini that is 128 x 2304 x 2304 float32 = 2.7 GB for the
    result plus 5.4 GB for the lo/hi/stack intermediates -- a ~13 GB peak
    on a 13 GB Kaggle T4, which swaps or OOMs.

    Decoding a few experts at a time keeps the peak at a few hundred MB
    with identical results (each expert is independent).
    """
    e = codes_u8.shape[0]
    out = []
    for start in range(0, e, batch):
        stop = min(start + batch, e)
        out.append(decode_nvfp4_experts(
            codes_u8[start:stop],
            block_scale[start:stop],
            amax[start:stop],
            denominator,
        ))
    return torch.cat(out, dim=0)


def decode_nvfp4_expert(codes_u8: torch.Tensor,
                        block_scale: torch.Tensor,
                        amax: torch.Tensor,
                        denominator: float = NVFP4_DENOMINATOR) -> torch.Tensor:
    """Decode ONE NVFP4 expert: [rows, cols//2] codes -> [rows, cols] float32.

    Decoding expert-by-expert keeps the peak at ~21 MB per expert instead
    of the ~13 GB that materializing a whole 128-expert bank costs.  The
    compressor encodes each expert straight after decoding it, so it never
    needs more than one decoded expert at a time.
    """
    return decode_nvfp4_experts(
        codes_u8.unsqueeze(0),
        block_scale.unsqueeze(0),
        amax.reshape(1),
        denominator,
    )[0]


def decode_mxfp8_experts(weights_f8: torch.Tensor,
                         scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode MXFP8 expert weights.

    Args:
        weights_f8: float8_e4m3 [E, rows, cols]
        scale_u8:  uint8 [E, rows, cols//32] - ue8m0 exponents.

    Returns:
        float32 [E, rows, cols] with the decoded weights.
    """
    vals = weights_f8.to(torch.float32)
    exp = scale_u8.to(torch.int32)
    scales = torch.pow(torch.tensor(2.0, device=vals.device, dtype=torch.float32),
                        (exp - UE8M0_BIAS).to(torch.float32))
    # one exponent per 32 values along the last dimension
    scales = scales.repeat_interleave(32, dim=-1)[..., : vals.shape[-1]]
    return vals * scales


def expert_tensor_kind(name: str, dtype: str) -> str | None:
    """Classify an expert-related tensor.

    Returns:
        ``"nvfp4_weight"``, ``"mxfp8_weight"``, ``"side"`` (a dequantization
        partner that must be copied verbatim, never decomposed) or None for
        tensors that are not expert weights at all.

    Only the EXACT base names match; ``*_weight_scale``, ``*_weight_amax``
    and ``*_outer_scale_denominator`` are classified as side tensors.
    """
    if ".mlp.experts." not in name:
        return None
    if name.endswith(".w13_weight") or name.endswith(".w2_weight"):
        if dtype == "U8":
            return "nvfp4_weight"
        if dtype == "F8_E4M3":
            return "mxfp8_weight"
        return None
    if name.endswith(".w13_weight_scale") or name.endswith(".w2_weight_scale") \
            or name.endswith(".w13_weight_amax") or name.endswith(".w2_weight_amax") \
            or name.endswith(".w13_weight_outer_scale_denominator") \
            or name.endswith(".w2_weight_outer_scale_denominator"):
        return "side"
    return None
