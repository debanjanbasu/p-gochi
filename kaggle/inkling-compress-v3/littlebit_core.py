"""Core LittleBit-2 quantization primitives for Qwen3.8-Flash-Next.

Self-contained (does not import the LittleBit repo) so it can run on Kaggle
without a git checkout, but numerically identical to SamsungLabs/LittleBit
commit 0ceadcf:

  * split_dim selection:  LittleBitLinear._estimate_split_dim / _finalize_split_dim
  * effective bits:       LittleBitLinear._compute_eff_bits
  * decomposition:        LittleBitLinear._decompose_matrix
      - torch.svd_lowrank(q=split) -> U, V
      - Joint ITQ rotation (LittleBit-2 init): R = Vt.T @ U.T iterated
      - rank-one decomposition of |U| and |V| -> (u1,u2), (v1,v2)
  * binarization: sign(U), sign(V) with 0 -> +1
  * packing:              LittleBit's binary_packer (row-major, lsb-first, 32 bits/word)

Forward reconstruction (LittleBitLinear._compute_forward):
    W_hat = (U * (u1 @ u2)) @ (V * (v1 @ v2)).T
which is exact: Uq/Vq are +-1 and the scales carry the magnitude.

Artifact layout per quantized matrix (one "chunk"):
    <name>.U_packed   int32 [out, ceil(split/32)]     packed +-1 signs of U
    <name>.U_shape    int64 [2]                      (out, split)
    <name>.V_packed   int32 [split, ceil(in/32)]      packed +-1 signs of V
    <name>.V_shape    int64 [2]                      (split, in)
    <name>.u1         bf16 [1, out]
    <name>.u2         bf16 [1, split]
    <name>.v1         bf16 [1, split]
    <name>.v2         bf16 [1, in]
"""
from __future__ import annotations

import math
import re

import torch


# --------------------------------------------------------------------------
# split_dim / effective-bit formulas (verbatim from LittleBit)
# --------------------------------------------------------------------------
def estimate_split_dim(a: int, b: int, eff_bit_target: float, residual: bool = False) -> float | None:
    """LittleBitLinear._estimate_split_dim"""
    if eff_bit_target is None or a * b == 0:
        return None
    base = a + b + 16
    if residual:
        numerator = a * b * eff_bit_target - 32 * (a + b)
        denominator = 2 * base
    else:
        numerator = a * b * eff_bit_target - 16 * (a + b)
        denominator = base
    return numerator / denominator if denominator else None


def finalize_split_dim(split_float: float | None, split_default: int = 1024,
                       min_split_dim: int = 8) -> int:
    """LittleBitLinear._finalize_split_dim: round down to a multiple of 8."""
    cand = split_float if split_float is not None else split_default
    cand = int(cand) if cand is not None else 0
    cand = (cand // 8) * 8
    if cand == 0:
        cand = min_split_dim
    return max(cand, min_split_dim)


def compute_eff_bits(a: int, b: int, s: int, residual: bool = False) -> float:
    """LittleBitLinear._compute_eff_bits"""
    if a * b == 0:
        return float("inf")
    if residual:
        num = s * 2 * (a + b + 16) + 32 * (a + b)
    else:
        num = s * (a + b + 16) + 16 * (a + b)
    return num / (a * b)


def split_for(a: int, b: int, eff_bit: float, min_split_dim: int = 8) -> int:
    """Final split_dim for an (in=a, out=b) matrix, clamped to the matrix rank."""
    est = estimate_split_dim(a, b, eff_bit, False)
    s = finalize_split_dim(est, 1024, min_split_dim)
    # A split larger than the matrix rank breaks the SVD and wastes space.
    return max(1, min(s, a, b))


# --------------------------------------------------------------------------
# packing (LittleBit binary_packer, lsb-first, 32 bits per word)
# --------------------------------------------------------------------------
def binary_pack(tensor: torch.Tensor) -> torch.Tensor:
    """Pack a {-1,+1} int8 matrix into row-major 32-bit words (LittleBit format)."""
    if tensor.dtype != torch.int8:
        raise TypeError("Input tensor must be int8.")
    n_rows, n_cols = tensor.shape
    words_per_row = (n_cols + 31) // 32
    pad = words_per_row * 32 - n_cols
    if pad:
        tensor = torch.cat(
            [tensor, torch.ones((n_rows, pad), dtype=tensor.dtype, device=tensor.device)], dim=1
        )
    bits = ((1 - tensor) // 2).int()
    bits = bits.reshape(n_rows, words_per_row, 32)
    wts = (2 ** torch.arange(32, dtype=torch.int32, device=tensor.device)).int()
    return (bits * wts).sum(dim=2, dtype=torch.int32).contiguous()


def binary_unpack(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Inverse of binary_pack: returns {-1,+1} int8 of the given shape."""
    n_rows, n_cols = shape
    words_per_row = (n_cols + 31) // 32
    if packed.shape != (n_rows, words_per_row):
        raise ValueError(f"packed shape {tuple(packed.shape)} != expected {(n_rows, words_per_row)}")
    unpacked = torch.zeros(n_rows, words_per_row * 32, dtype=torch.int8, device=packed.device)
    arange = torch.arange(32, device=packed.device)
    for w in range(words_per_row):
        word_data = packed[:, w]
        bits = (word_data.unsqueeze(1) >> arange) & 1
        unpacked[:, w * 32:(w + 1) * 32] = bits.to(torch.int8)
    return (1 - 2 * unpacked[:, :n_cols]).to(torch.int8)


# --------------------------------------------------------------------------
# decomposition
# --------------------------------------------------------------------------
def _rank_one_decompose(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """LittleBitLinear._rank_one_decompose: SVD rank-1 of |x|."""
    u, s, v = torch.svd_lowrank(x.to(torch.float32), q=1)
    vh = v.t()
    sqrt_s0 = torch.sqrt(s[0])
    u_component = (u[:, :1] * sqrt_s0).t().contiguous()
    v_component = (sqrt_s0 * vh[:1, :]).contiguous()
    return u_component, v_component


def _itq_rotation(x: torch.Tensor, n_iter: int = 50) -> torch.Tensor:
    """LittleBitLinear._compute_itq_rotation: Joint-ITQ (LittleBit-2 init)."""
    with torch.no_grad():
        _, dim = x.shape
        x_f = x.float()
        r = torch.empty((dim, dim), device=x.device, dtype=torch.float32)
        torch.nn.init.orthogonal_(r)
        for _ in range(n_iter):
            z = x_f @ r
            b = torch.sign(z)
            m = b.t() @ x_f
            u_p, _, vt_p = torch.linalg.svd(m, full_matrices=False)
            r = vt_p.t() @ u_p.t()
        return r.to(x.dtype)


def decompose_matrix(weight: torch.Tensor, eff_bit: float = 0.1, use_itq: bool = True,
                     itq_n_iter: int = 50, min_split_dim: int = 8,
                     device: torch.device | None = None,
                     split: int | None = None):
    """Decompose one (out, in) matrix into LittleBit-2 factors.

    ``split`` overrides the automatic split_dim choice; it is used when a
    matrix is processed in row chunks, so that every chunk uses the split_dim
    computed from the *full* matrix (consistent quality across chunks).

    Returns (pieces, split, eff_actual) where pieces holds CPU tensors:
        U_packed int32, U_shape int64, V_packed int32, V_shape int64,
        u1/u2/v1/v2 bf16.
    """
    orig_device = weight.device
    calc_device = device if device is not None else orig_device
    out_f, in_f = weight.shape
    if split is None:
        split = split_for(in_f, out_f, eff_bit, min_split_dim)
    split = max(1, min(int(split), out_f, in_f))
    eff_actual = compute_eff_bits(in_f, out_f, split, False)

    x = weight.to(calc_device, torch.float32)
    u_t, s_t, v_t = torch.svd_lowrank(x, q=split)
    sqrt_s = torch.sqrt(torch.diag(s_t))[:, :split]
    u = (u_t @ sqrt_s).contiguous()
    v = (sqrt_s.t() @ v_t.t()).contiguous()

    if use_itq:
        x_combined = torch.cat([u, v.t()], dim=0).to(torch.float32)
        r = _itq_rotation(x_combined, n_iter=itq_n_iter)
        u = (u @ r).contiguous()
        v = (r.t() @ v).contiguous()
        del x_combined, r

    v1, v2 = _rank_one_decompose(torch.abs(v))
    u1, u2 = _rank_one_decompose(torch.abs(u))

    uq = torch.sign(u).to(torch.int8)
    vq = torch.sign(v).to(torch.int8)
    uq[uq == 0] = 1
    vq[vq == 0] = 1

    pieces = {
        "U_packed": binary_pack(uq.cpu()),
        "U_shape": torch.tensor([out_f, split], dtype=torch.long),
        "V_packed": binary_pack(vq.cpu()),
        "V_shape": torch.tensor([split, in_f], dtype=torch.long),
        "u1": u1.to(torch.bfloat16).cpu(),
        "u2": u2.to(torch.bfloat16).cpu(),
        "v1": v1.to(torch.bfloat16).cpu(),
        "v2": v2.to(torch.bfloat16).cpu(),
    }
    del x, u, v, u_t, s_t, v_t
    if calc_device.type == "cuda":
        torch.cuda.empty_cache()
    return pieces, split, eff_actual


def reconstruct(pieces: dict) -> torch.Tensor:
    """Rebuild the approximated weight matrix (out, in) from artifact pieces."""
    u_shape = tuple(pieces["U_shape"].tolist())
    v_shape = tuple(pieces["V_shape"].tolist())
    uq = binary_unpack(pieces["U_packed"], u_shape).to(torch.float32)
    vq = binary_unpack(pieces["V_packed"], v_shape).to(torch.float32)
    u1 = pieces["u1"].to(torch.float32).reshape(-1)
    u2 = pieces["u2"].to(torch.float32).reshape(-1)
    v1 = pieces["v1"].to(torch.float32).reshape(-1)
    v2 = pieces["v2"].to(torch.float32).reshape(-1)
    u = uq * (u1.unsqueeze(1) @ u2.unsqueeze(0))       # (out, split)
    v = vq * (v1.unsqueeze(1) @ v2.unsqueeze(0))       # (split, in)
    return u @ v


def chunk_bounds(rows: int, cols: int, max_elems: int) -> list[tuple[int, int]]:
    """Balanced row ranges whose float32 element count stays under max_elems.

    Remainders are redistributed: a 1-row chunk would be decomposed at rank 1
    and lose that row, so chunks are kept near-equal in size.
    """
    if rows <= 0:
        return []
    if cols <= 0 or rows * cols <= max_elems:
        return [(0, rows)]
    n_chunks = min(max(1, math.ceil(rows * cols / max_elems)), rows)
    base, extra = divmod(rows, n_chunks)
    bounds, start = [], 0
    for i in range(n_chunks):
        end = start + base + (1 if i < extra else 0)
        bounds.append((start, end))
        start = end
    return bounds


# --------------------------------------------------------------------------
# artifact (de)serialization helpers shared by the verifier and the loader
# --------------------------------------------------------------------------
PIECE_SUFFIXES = (".U_packed", ".U_shape", ".V_packed", ".V_shape",
                  ".u1", ".u2", ".v1", ".v2")


def group_pieces(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Group the flat factor tensors into per-matrix dictionaries.

    A group's key is the source tensor name, optionally with an
    ``.expertNNNN`` suffix and an ``.chunkNNNN`` suffix.

    Stacked MoE expert groups keep an extra leading expert dimension: the
    group's ``U_packed`` is ``[E, out, words]`` and ``u1`` is ``[E, out]``.
    """
    groups: dict[str, dict[str, torch.Tensor]] = {}
    for tname, tensor in tensors.items():
        for suf in PIECE_SUFFIXES:
            if tname.endswith(suf):
                key = tname[: -len(suf)]
                groups.setdefault(key, {})[suf[1:]] = tensor
                break
    return groups


def is_stacked_expert_group(group: dict[str, torch.Tensor]) -> bool:
    """True when the group holds one factor set per MoE expert."""
    u = group.get("U_packed")
    return u is not None and u.ndim == 3


def decode_group(group: dict[str, torch.Tensor], expert_idx: int | None = None):
    """Return (U_sign, V_sign, scales) for one factor group.

    For a stacked expert group, ``expert_idx`` selects the expert.
    """
    if is_stacked_expert_group(group):
        if expert_idx is None:
            raise ValueError("expert_idx is required for a stacked expert group")
        u_shape = tuple(group["U_shape"].tolist())
        v_shape = tuple(group["V_shape"].tolist())
        uq = binary_unpack(group["U_packed"][expert_idx], u_shape).to(torch.float32)
        vq = binary_unpack(group["V_packed"][expert_idx], v_shape).to(torch.float32)
        scales = {
            "u1": group["u1"][expert_idx].to(torch.float32).reshape(-1),
            "u2": group["u2"][expert_idx].to(torch.float32).reshape(-1),
            "v1": group["v1"][expert_idx].to(torch.float32).reshape(-1),
            "v2": group["v2"][expert_idx].to(torch.float32).reshape(-1),
        }
        return uq, vq, scales

    u_shape = tuple(group["U_shape"].tolist())
    v_shape = tuple(group["V_shape"].tolist())
    uq = binary_unpack(group["U_packed"], u_shape).to(torch.float32)
    vq = binary_unpack(group["V_packed"], v_shape).to(torch.float32)
    scales = {
        "u1": group["u1"].to(torch.float32).reshape(-1),
        "u2": group["u2"].to(torch.float32).reshape(-1),
        "v1": group["v1"].to(torch.float32).reshape(-1),
        "v2": group["v2"].to(torch.float32).reshape(-1),
    }
    return uq, vq, scales


def split_group_key(key: str) -> tuple[str, int | None, int | None]:
    """Split a group key into (base name, expert index, chunk index).

    The delimiters are ``.chunkNNNN`` and ``.expertNNNN`` (a dot followed by
    digits).  Note that source names contain ``.experts.`` (plural), so the
    match must be on ``.expert`` followed by digits only.
    """
    base = key
    expert_idx = None
    chunk_idx = None

    m = re.search(r"\.chunk(\d+)$", base)
    if m:
        chunk_idx = int(m.group(1))
        base = base[: m.start()]

    m = re.search(r"\.expert(\d+)$", base)
    if m:
        expert_idx = int(m.group(1))
        base = base[: m.start()]

    return base, expert_idx, chunk_idx


def reconstruct_group(group: dict[str, torch.Tensor], expert_idx: int | None = None) -> torch.Tensor:
    """Rebuild the approximated weight matrix (out, in) from a factor group."""
    uq, vq, scales = decode_group(group, expert_idx)
    u = uq * (scales["u1"].unsqueeze(1) @ scales["u2"].unsqueeze(0))   # (out, split)
    v = vq * (scales["v1"].unsqueeze(1) @ scales["v2"].unsqueeze(0))   # (split, in)
    return u @ v


def littlebit_forward(x: torch.Tensor, uq: torch.Tensor, vq: torch.Tensor,
                      scales: dict[str, torch.Tensor]) -> torch.Tensor:
    """LittleBitLinear._compute_forward.

    y = ((((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T) * u1
    """
    v2, v1, u2, u1 = scales["v2"], scales["v1"], scales["u2"], scales["u1"]
    y = (x * v2) @ vq.t()
    y = y * (v1 * u2)
    y = y @ uq.t()
    return y * u1

