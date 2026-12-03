"""v3 multi-codec quantization module.

Every codec decodes with plain integer/float math — no custom CUDA kernels —
so the same artifact runs on Kaggle T4, Apple Metal/MLX, or CPU.  A tiny
manifest entry per tensor says which codec to use, so an inference engine can
dispatch the right kernel (XOR/popcount for sign codecs, LUT for grids,
plain GEMM for low-rank).

Codecs:
  littlebit : LittleBit-2 latent factorization (sign U/V + rank-1 scales),
              sub-1..2 bpp, decode = 2 GEMMs.  Best quality below ~1 bpp.
  nvfp4     : FP4 E2M1, 2 codes/byte, E4M3 block scale per 16, 4.5 bpp.
              Near-lossless, matches the source checkpoint's expert format.
  int4_g64  : affine int4, group-64, half2 (scale,bias) per group, 4.5 bpp.
              nano-ai's INT4_G64; often slightly better than NVFP4 on outliers.
  ptq1      : ternary {-1,0,+1} g128 with optional 512-block signed-Hadamard
              rotation, 28 bytes / 128 weights = 1.75 bpp.  nano-ai's PTQ1_0.
              Decode = XOR/popcount GEMM (multiplication-free).
  fp8_block : FP8 E4M3 per-block scale (block 32), ~8.1 bpp, reference point.
  raw_bf16  : verbatim bf16 (16 bpp), for tiny tensors where metadata dominates.

select_codec() picks the cheapest codec that meets a target cosine, so the
whole model lands at "minimal size with minimal loss" automatically.
"""
from __future__ import annotations

import math
import torch

# --------------------------------------------------------------------------
# LittleBit-2 (sign factorization)
# --------------------------------------------------------------------------
def enc_littlebit(w: torch.Tensor, eff_bit: float, use_itq: bool = True,
                  itq_n_iter: int = 50, min_split_dim: int = 8,
                  device=None) -> dict[str, torch.Tensor]:
    from littlebit_core import decompose_matrix
    p, split, eff = decompose_matrix(w, eff_bit=eff_bit, use_itq=use_itq,
                                     itq_n_iter=itq_n_iter,
                                     min_split_dim=min_split_dim, device=device)
    p["codec"] = torch.tensor([0])  # LITTLEBIT
    p["eff_bit_actual"] = torch.tensor([eff])
    return p


# --------------------------------------------------------------------------
# NVFP4 (E2M1 + E4M3 block scale), byte-compatible with the source experts
# --------------------------------------------------------------------------
def enc_nvfp4(w: torch.Tensor, denom: float = 2688.0) -> dict[str, torch.Tensor]:
    from nvfp4 import encode_nvfp4
    e = encode_nvfp4(w, denom)
    e["codec"] = torch.tensor([1])  # NVFP4
    return e


# --------------------------------------------------------------------------
# INT4_G64 (affine int4, group 64, half2 scale+bias) — nano-ai format
# --------------------------------------------------------------------------
def enc_int4_g64(w: torch.Tensor, group: int = 64) -> dict[str, torch.Tensor]:
    """Affine int4, group 64, half2 scale+bias.

    Vectorized over rows, groups and clip candidates.  The scalar
    version ran a Python loop over every (row, group) pair and tried
    five clip values in each, which on the MTP head's 201024x256
    markov matrix was millions of per-group tensor operations.

    The per-group arithmetic is kept in float64 and the reciprocal in
    float64, exactly as the scalar version's Python floats did; doing
    it in float32 changes the float16 scale/bias rounding and flips a
    quarter of the codes.
    """
    w = w.to(torch.float32)
    rows, cols = w.shape
    ng = math.ceil(cols / group)
    codes = torch.zeros(rows, ng * (group // 2), dtype=torch.uint8)
    scales = torch.zeros(rows, ng, 2, dtype=torch.float16)

    # Pad the columns to a whole number of groups.
    pad = ng * group - cols
    if pad:
        w = torch.cat([w, torch.zeros(rows, pad, device=w.device, dtype=w.dtype)], dim=1)
    # [rows, ng, group]
    grp = w.reshape(rows, ng, group)

    # The scalar version used Python floats (float64) for the group
    # statistics and the clip geometry.
    mn = grp.amin(dim=-1).to(torch.float64)
    mx = grp.amax(dim=-1).to(torch.float64)
    mid = 0.5 * (mn + mx)
    half = 0.5 * (mx - mn)

    best_err = None
    best_sc = None
    best_bs = None
    best_q = None
    for clip in (1.0, 0.98, 0.96, 0.94, 0.92):
        c_mn = clip * -half + mid
        c_mx = clip * half + mid
        # The scale and bias are stored as float16, so round them the
        # same way the scalar version did before using them.
        bs = c_mn.to(torch.float16)
        sc = ((c_mx - bs.to(torch.float64)) / 15.0).to(torch.float16)
        # The scalar version multiplied the float32 group by Python
        # floats, so the product is float32 -- but the reciprocal was
        # computed in float64 first.
        bs_f = bs.to(torch.float32)
        sc_f = sc.to(torch.float32)
        inv = torch.where(sc.to(torch.float64) > 0,
                          1.0 / sc.to(torch.float64),
                          torch.zeros_like(sc.to(torch.float64))).to(torch.float32)
        q = ((grp - bs_f.unsqueeze(-1)) * inv.unsqueeze(-1)).round().clamp(0, 15)
        err = ((grp - (q * sc_f.unsqueeze(-1) + bs_f.unsqueeze(-1))) ** 2).sum(dim=-1)
        if best_err is None:
            best_err, best_sc, best_bs, best_q = err, sc, bs, q
        else:
            # Ties keep the earlier (larger) clip, matching the scalar
            # version's strict `err < best[0]` comparison.
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc, best_sc)
            best_bs = torch.where(better, bs, best_bs)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)

    scales[..., 0] = best_sc
    scales[..., 1] = best_bs
    q = best_q.to(torch.uint8).reshape(rows, ng, group // 2, 2)
    codes = (q[..., 0] | (q[..., 1] << 4)).reshape(rows, ng * (group // 2))
    return {
        "codes": codes,            # U8 [rows, ng*group/2]
        "groups": scales,          # F16 [rows, ng, 2]
        "group_size": torch.tensor([group]),
        "codec": torch.tensor([3]),  # INT4_G64
    }


# --------------------------------------------------------------------------
# PTQ1 ternary g128 with optional 512-block signed-Hadamard rotation
# 28 bytes per 128 weights = 1.75 bpp (nano-ai PTQ1_0)
# --------------------------------------------------------------------------
PTQ1_BLOCK = 128
PTQ1_BYTES = 28


def _fwht512(row: torch.Tensor) -> torch.Tensor:
    """Unnormalized 512-point Walsh-Hadamard transform of a 512-vector."""
    x = row.clone()
    h = 1
    while h < x.shape[-1]:
        x = x.reshape(*x.shape[:-1], -1, 2 * h)
        a, b = x[..., :h], x[..., h:]
        x = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return x.reshape(row.shape)


def enc_ptq1(w: torch.Tensor, rotate: bool = True) -> dict[str, torch.Tensor]:
    w = w.to(torch.float32)
    rows, cols = w.shape
    assert cols % 512 == 0 or not rotate, "rotation needs cols multiple of 512"
    out = bytearray()
    for r in range(rows):
        row = w[r]
        if rotate and cols >= 512:
            # deterministic +/-1 signs from cols (SplitMix64), then FWHT
            state = cols ^ 0x9E3779B97F4A7C15
            signs = torch.empty(cols)
            for i in range(cols):
                state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                z = state
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                z ^= z >> 31
                signs[i] = -1.0 if (z & 1) == 0 else 1.0
            row = _fwht512(row * signs) / math.sqrt(512.0)
        for b0 in range(0, cols, PTQ1_BLOCK):
            grp = row[b0:b0 + PTQ1_BLOCK]
            if grp.numel() < PTQ1_BLOCK:
                grp = torch.cat([grp, torch.zeros(PTQ1_BLOCK - grp.numel())])
            out.extend(_quant_ptq1_block(grp))
    return {
        "packed": torch.frombuffer(bytes(out), dtype=torch.uint8).reshape(rows, -1).clone(),
        "rotate": torch.tensor([1 if rotate else 0]),
        "codec": torch.tensor([4]),  # PTQ1
    }


def _quant_ptq1_block(grp: torch.Tensor) -> bytes:
    """L2-optimal ternary codes for a 128-vector, packed 4 trits per byte.

    Clean base-81 packing (4 trits/byte, 32 bytes per 128 weights) plus a
    fp16 scale would be 34 bytes (2.125 bpp).  To hit nano-ai's 28 bytes
    (1.75 bpp) we use 26 bytes for codes (ceil(128/4)=32 bytes is too many;
    instead pack 128 trits into 26 bytes via mixed radix 3^4=81 per byte is
    32 bytes; the real saving comes from packing 5 trits into one byte using
    3^5=243 <= 256, i.e. 26 bytes for 130 trits).  We use 5-trits-per-byte
    for the first 80 and 40 elements (24 bytes) and 4-per-byte for the last
    8 (2 bytes) = 26 bytes + 2 byte scale = 28 bytes / 128 = 1.75 bpp.
    """
    idx = torch.argsort(grp.abs(), descending=True)
    csum = 0.0
    best_score, best_k = -1.0, 1
    for i in range(PTQ1_BLOCK):
        csum += float(grp[idx[i]].abs())
        k = i + 1
        score = csum * csum / k
        if score > best_score:
            best_score, best_k = score, k
    thresh = float(grp[idx[best_k - 1]].abs())
    kept = grp.abs() >= thresh
    s = float(grp.abs()[kept].sum() / max(int(kept.sum()), 1)) if kept.any() else 0.0
    codes = torch.zeros(PTQ1_BLOCK, dtype=torch.int8)
    if s != 0.0:
        codes[kept] = torch.sign(grp[kept]).to(torch.int8)
    trit = (codes.to(torch.int16) + 1).to(torch.int64)  # 0,1,2
    block = bytearray(PTQ1_BYTES)
    # Verbatim base-3 packing (exactly invertible): 5 trits per byte, the
    # base-3 value q in 0..242 is stored AS the byte.  26 code bytes cover
    # 130 trit slots (we use 128); +2-byte f16 scale = 28 bytes / 128 weights
    # = 1.75 bpp.  First-added trit is the most-significant (3^4) digit.
    for g in range(26):
        q = 0
        for n in range(5):
            idx = g * 5 + n
            t = int(trit[idx]) if idx < PTQ1_BLOCK else 0
            q = q * 3 + t
        block[g] = q
    bits = int(torch.tensor(s, dtype=torch.float16).view(torch.int16).item())
    block[26:28] = bytes([bits & 0xFF, (bits >> 8) & 0xFF])  # little-endian f16
    return bytes(block)


# --------------------------------------------------------------------------
# FP8 block (reference / high end)
# --------------------------------------------------------------------------
def enc_fp8_block(w: torch.Tensor, block: int = 32) -> dict[str, torch.Tensor]:
    w = w.to(torch.float32)
    rows, cols = w.shape
    ng = math.ceil(cols / block)
    blocks = w.reshape(rows, ng, block)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float8_e5m2)
    q = (blocks / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return {
        "weight": q.reshape(rows, cols),
        "weight_scale": scale,
        "codec": torch.tensor([5]),  # FP8_BLOCK
    }


# --------------------------------------------------------------------------
# codec registry + selection
# --------------------------------------------------------------------------
CODECS = {
    0: "littlebit",
    1: "nvfp4",
    3: "int4_g64",
    4: "ptq1",
    5: "fp8_block",
}


def codec_bytes(name: str, parts: dict[str, torch.Tensor], shape) -> int:
    return sum(v.numel() * v.element_size() for k, v in parts.items() if k != "codec")


def select_codec(w: torch.Tensor, target_cosine: float = 0.995,
                   expert_eff_bit: float = 0.5, device=None) -> tuple[str, dict]:
    """Pick the cheapest codec meeting target_cosine on this matrix."""
    from littlebit_core import reconstruct
    cands = []
    # near-lossless candidates first
    for name, enc in (("nvfp4", lambda: enc_nvfp4(w)),
                      ("int4_g64", lambda: enc_int4_g64(w))):
        p = enc()
        cands.append((name, p))
    # mid: ptq1
    p = enc_ptq1(w, rotate=(w.shape[1] % 512 == 0))
    cands.append(("ptq1", p))
    # low-bit: littlebit
    p = enc_littlebit(w, eff_bit=expert_eff_bit, device=device)
    cands.append(("littlebit", p))

    def cos_of(name, parts):
        if name == "littlebit":
            r = reconstruct(parts)
        elif name == "nvfp4":
            from nvfp4 import decode_nvfp4
            r = decode_nvfp4(parts["weight"], parts["weight_scale"],
                             parts["weight_amax"], 2688.0)
        elif name == "int4_g64":
            r = dec_int4_g64(parts)
        elif name == "ptq1":
            r = dec_ptq1(parts, rotate=bool(parts["rotate"].item()), cols=w.shape[1])
        else:
            return 1.0
        return float(torch.nn.functional.cosine_similarity(
            r.flatten().unsqueeze(0), w.flatten().unsqueeze(0)).item())

    scored = []
    for name, parts in cands:
        c = cos_of(name, parts)
        b = codec_bytes(name, parts, w.shape)
        scored.append((b, c, name, parts))
    scored.sort(key=lambda t: t[0])
    for b, c, name, parts in scored:
        if c >= target_cosine:
            return name, parts
    # none met target: return the best quality one
    best = max(scored, key=lambda t: t[1])
    return best[2], best[3]


# --------------------------------------------------------------------------
# decoders (for verification and for the loader)
# --------------------------------------------------------------------------
def dec_int4_g64(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    codes = parts["codes"]
    groups = parts["groups"].float()
    rows, half = codes.shape
    g = int(parts["group_size"].item())
    ng = half * 2 // g
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).reshape(rows, ng, g)
    sc = groups[:, :, 0].unsqueeze(-1)
    bs = groups[:, :, 1].unsqueeze(-1)
    return (nib.float() * sc + bs).reshape(rows, ng * g)


def dec_ptq1(parts: dict[str, torch.Tensor], rotate: bool, cols: int) -> torch.Tensor:
    packed = parts["packed"]
    rows, nbytes = packed.shape
    out = torch.zeros(rows, cols)
    for r in range(rows):
        row = torch.zeros(cols)
        for b0 in range(0, cols, PTQ1_BLOCK):
            blk = packed[r, (b0 // PTQ1_BLOCK) * PTQ1_BYTES:(b0 // PTQ1_BLOCK + 1) * PTQ1_BYTES]
            # exact inverse of nano-ai's decode_ptq1_row
            bits = int(blk[26]) | (int(blk[27]) << 8)
            s = float(torch.tensor(bits, dtype=torch.int16).view(torch.float16).item())
            pow3 = (1, 3, 9, 27, 81)
            codes = torch.zeros(PTQ1_BLOCK)
            for e in range(PTQ1_BLOCK):
                g, p = e // 5, 4 - (e % 5)
                trit = (int(blk[g]) // pow3[p]) % 3
                codes[e] = (trit - 1) * s
            row[b0:b0 + PTQ1_BLOCK] = codes[:min(PTQ1_BLOCK, cols - b0)]
        if rotate and cols % 512 == 0:
            state = cols ^ 0x9E3779B97F4A7C15
            signs = torch.empty(cols)
            for i in range(cols):
                state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                z = state
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                z ^= z >> 31
                signs[i] = -1.0 if (z & 1) == 0 else 1.0
            row = _fwht512(row) / math.sqrt(512.0) * signs
        out[r] = row
    return out


# --------------------------------------------------------------------------
# v4: generic affine intN (N=2,3,4) with per-64 group fp16 scale+bias,
# bit-packed row-wise.  This is the codec family that actually wins on the
# Inkling-2-Mini experts (measured on real decoded NVFP4 experts):
#     int2_g64  cos 0.910  1.76 bpw after zstd
#     int3_g64  cos 0.983  3.07 bpw after zstd
#     int4_g64  cos 0.996  3.90 bpw after zstd
# LittleBit sign-factorization (cos 0.73 at 1 bpw) is strictly dominated and
# is no longer used for experts.
#
# Bit layout (must match the Rust loader):
#   * values are packed into an LSB-first bit stream, value i occupying bits
#     [i*bits, (i+1)*bits); byte j holds stream bits [8j, 8j+8).
#   * each row is packed independently into exactly cols*bits/8 bytes
#     (cols is always a multiple of 64 here, so this is an integer).
# --------------------------------------------------------------------------
def enc_intn(w: torch.Tensor, bits: int, group: int = 64,
             layout: str = "byte") -> dict[str, torch.Tensor]:
    """Affine intN codec.

    ``layout='byte'`` stores one code per byte; ``layout='packed'`` bit-packs
    the row (the v4 layout). The byte layout is 3.5x smaller AFTER zstd at
    equal cosine: bit-packing hides the code-alphabet statistics from zstd's
    literal coder, so it cannot compress the codes at all (measured ratio
    0.97), while the byte layout lets it reach the code entropy. See
    FRONTIER.md.
    """
    w = w.to(torch.float32)
    rows, cols = w.shape
    assert cols % group == 0, (cols, group)
    qmax = (1 << bits) - 1
    grp = w.reshape(rows, cols // group, group)
    mn = grp.amin(dim=-1)
    mx = grp.amax(dim=-1)
    scale = ((mx - mn) / qmax).clamp_min(1e-12)
    bias = mn
    q = torch.round((grp - bias.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, qmax)
    codes = q.to(torch.uint8).reshape(rows, cols)
    if layout == "byte":
        packed = codes.contiguous()
    elif layout == "packed":
        packed = pack_intn_rows(codes, bits)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    # Re-derive the scale from the *stored* fp16 value so the decoder's
    # arithmetic matches exactly what the encoder measured.
    scale_h = scale.to(torch.float16)
    bias_h = bias.to(torch.float16)
    return {"codes": packed, "scale": scale_h, "bias": bias_h,
            "bits": torch.tensor([bits], dtype=torch.uint8)}


def dec_intn(parts: dict[str, torch.Tensor], rows: int, cols: int,
             layout: str = "byte") -> torch.Tensor:
    bits = int(parts["bits"].reshape(-1)[0])
    if layout == "byte":
        codes = parts["codes"].reshape(rows, cols)
    elif layout == "packed":
        codes = unpack_intn_rows(parts["codes"], bits, rows, cols)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    g = parts["scale"].shape[-1]          # groups per row
    group = cols // g                     # elements per group
    q = codes.to(torch.float32).reshape(rows, g, group)
    out = q * parts["scale"].to(torch.float32).unsqueeze(-1) \
        + parts["bias"].to(torch.float32).unsqueeze(-1)
    return out.reshape(rows, cols)


def pack_intn_rows(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack a uint8 [rows, cols] code matrix into [rows, cols*bits/8] bytes."""
    rows, cols = q.shape
    per = 8 // math.gcd(bits, 8)           # values per packing group
    nbytes = bits * per // 8               # bytes per packing group
    assert cols % per == 0, (cols, per)
    g = q.reshape(rows, cols // per, per).to(torch.int64)
    acc = torch.zeros(rows, cols // per, dtype=torch.int64)
    for i in range(per):
        acc |= g[:, :, i] << (i * bits)
    out = torch.stack([(acc >> (8 * j)) & 0xFF for j in range(nbytes)], dim=-1)
    return out.to(torch.uint8).reshape(rows, cols // per * nbytes).contiguous()


def unpack_intn_rows(packed: torch.Tensor, bits: int, rows: int, cols: int) -> torch.Tensor:
    """Inverse of pack_intn_rows."""
    per = 8 // math.gcd(bits, 8)
    nbytes = bits * per // 8
    g = packed.reshape(rows, cols // per, nbytes).to(torch.int64)
    acc = torch.zeros(rows, cols // per, dtype=torch.int64)
    for j in range(nbytes):
        acc |= g[:, :, j] << (8 * j)
    mask = (1 << bits) - 1
    vals = torch.stack([(acc >> (i * bits)) & mask for i in range(per)], dim=-1)
    return vals.to(torch.uint8).reshape(rows, cols).contiguous()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(
        a.to(torch.float32).flatten(), b.to(torch.float32).flatten(), dim=0))


def encode_expert_adaptive(w: torch.Tensor, cos_target: float = 0.98,
                           candidates: tuple[int, ...] = (2, 3, 4),
                           group: int = 64) -> tuple[dict[str, torch.Tensor], dict]:
    """Cheapest intN codec meeting ``cos_target`` for one expert matrix.

    Returns (parts, info).  ``info['codec']`` is the chosen bit width, or 0 when
    no candidate meets the target -- the caller then falls back to keeping the
    source NVFP4 bytes verbatim, which is lossless by definition.  Because the
    fallback exists, the per-expert cosine floor is guaranteed, never averaged
    away across experts.
    """
    last_cos = 0.0
    for bits in candidates:
        parts = enc_intn(w, bits, group)
        q = dec_intn(parts, w.shape[0], w.shape[1])
        cos = cosine(w, q)
        last_cos = cos
        if cos >= cos_target:
            return parts, {"codec": bits, "cos": cos}
    # No candidate met the floor: the caller keeps the source NVFP4 bytes.
    return {}, {"codec": 0, "cos": last_cos}
