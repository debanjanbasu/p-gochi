"""Codec bake-off on real Inkling-2-Mini expert matrices.

The LittleBit frontier probe showed sign-factorization tops out at cos ~0.73
at 1 bpw on these experts, which is far from near-lossless.  This probe compares
*every* codec we can ship, and scores each by the number that actually matters:
**zstd-22 compressed bytes**, not raw bytes.

Candidates:
  * nvfp4_verbatim  - keep the source NVFP4 bytes untouched (lossless baseline)
  * nvfp4_reencode  - re-encode the decoded weight as NVFP4 (4.25 bpw)
  * intN_g64        - affine intN (N=2,3,4) with per-64 group scale+bias
  * intN_g64+resR   - same plus a rank-R BF16 SVD residual of the error
  * ptq1            - ternary 1.75 bpw, optional 512-Hadamard rotation
  * ptq1+resR       - ternary plus residual
  * littlebit       - best LittleBit point from the frontier probe (reference)

Output: /tmp/probe_out/codec_bakeoff.json + a printed table sorted by
compressed bytes, and the cheapest codec meeting each cosine target.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import zstandard as zstd

SRC = "thinkingmachines/Inkling-2-Mini"
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_probe_src"))
WORK = Path(os.environ.get("LB_WORK", "/tmp/probe_out"))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def zbytes(parts: dict[str, torch.Tensor]) -> tuple[int, int]:
    """(raw, zstd-22) bytes of the serialized parts."""
    raw = b""
    for k in sorted(parts):
        t = parts[k]
        if t.dtype == torch.float8_e4m3fn:
            t = t.view(torch.uint8)
        raw += t.contiguous().numpy().tobytes() if t.dtype != torch.bfloat16 else \
            t.contiguous().view(torch.uint16).numpy().tobytes()
    comp = zstd.ZstdCompressor(level=22).compress(raw)
    return len(raw), len(comp)


def enc_intn_g64(w: torch.Tensor, bits: int, group: int = 64) -> dict[str, torch.Tensor]:
    """Affine intN with per-group fp16 scale+bias (nano-ai int4_g64 generalized)."""
    w = w.to(torch.float32)
    rows, cols = w.shape
    g = group
    assert cols % g == 0, (cols, g)
    qmax = (1 << bits) - 1
    grp = w.reshape(rows, cols // g, g)
    mn = grp.amin(dim=-1)
    mx = grp.amax(dim=-1)
    scale = ((mx - mn) / qmax).clamp_min(1e-12)
    bias = mn
    q = torch.round((grp - bias.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, qmax)
    codes = q.to(torch.uint8).reshape(rows, cols // g, g)
    return {"codes": codes, "scale": scale.to(torch.float16),
            "bias": bias.to(torch.float16), "bits": torch.tensor([bits])}


def dec_intn_g64(p: dict[str, torch.Tensor], rows: int, cols: int) -> torch.Tensor:
    g = p["codes"].shape[-1]
    q = p["codes"].to(torch.float32)
    out = q * p["scale"].to(torch.float32).unsqueeze(-1) + p["bias"].to(torch.float32).unsqueeze(-1)
    return out.reshape(rows, cols)


def pack_intn(parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Bit-pack uint8 codes into the minimum number of bytes (for sizing)."""
    codes = parts["codes"]
    bits = int(parts["bits"][0])
    flat = codes.reshape(-1).to(torch.int64)
    acc = torch.zeros(1, dtype=torch.int64)
    out = []
    cur = 0
    nb = 0
    for v in flat.tolist():
        cur |= int(v) << nb
        nb += bits
        while nb >= 8:
            out.append(cur & 0xFF)
            cur >>= 8
            nb -= 8
    if nb:
        out.append(cur & 0xFF)
    del acc
    return {"packed": torch.tensor(out, dtype=torch.uint8),
            "scale": parts["scale"], "bias": parts["bias"]}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inkling-compress-v3"))
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download
    from nvfp4 import encode_nvfp4, decode_nvfp4
    from quantize import enc_ptq1, dec_ptq1
    from residual import encode_residual, apply_residual
    from littlebit_core import decompose_matrix, reconstruct
    from inkling_dequant import (decode_mxfp8_experts, decode_nvfp4_experts,
                                 expert_tensor_kind)

    layers = [int(x) for x in os.environ.get("PROBE_LAYERS", "6").split(",") if x]
    experts = [int(x) for x in os.environ.get("PROBE_EXPERTS", "0").split(",") if x]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    index_path = hf_hub_download(repo_id=SRC, filename="model.safetensors.index.json",
                                 local_dir=str(DL))
    wmap = json.loads(Path(index_path).read_text())["weight_map"]

    targets = [f"model.llm.layers.{l}.mlp.experts.{w}" for l in layers
               for w in ("w13_weight", "w2_weight")]
    targets = [t for t in targets if t in wmap]
    for s in sorted({wmap[t] for t in targets}):
        hf_hub_download(repo_id=SRC, filename=s, local_dir=str(DL))
        log(f"fetched {s}")

    rows: list[dict] = []
    for name in targets:
        with safe_open(str(DL / wmap[name]), framework="pt", device="cpu") as f:
            kind = expert_tensor_kind(name, str(f.get_slice(name).get_dtype()).upper())
            base = name[: -len("weight")]
            src_codes = f.get_tensor(name)
            src_scale = f.get_tensor(base + "weight_scale")
            if kind == "nvfp4_weight":
                amax = f.get_tensor(base + "weight_amax")
                denom = float(f.get_tensor(base + "weight_outer_scale_denominator").reshape(-1)[0])
                decoded = decode_nvfp4_experts(src_codes, src_scale, amax, denom)
                verbatim = {"codes": src_codes, "scale": src_scale.view(torch.uint8),
                            "amax": amax}
            elif kind == "mxfp8_weight":
                decoded = decode_mxfp8_experts(src_codes, src_scale)
                verbatim = {"codes": src_codes, "scale": src_scale.view(torch.uint8)}
            else:
                log(f"skip {name} kind={kind}")
                continue
        log(f"{name}: kind={kind} shape={tuple(decoded.shape)}")

        for eidx in experts:
            w = decoded[eidx].to(torch.float32)
            rows_, cols_ = w.shape
            n = w.numel()
            wflat = w.flatten()
            wnorm = w.norm()
            src_v = {k: (v[eidx] if v.ndim == 3 or (v.ndim == 1 and v.shape[0] == decoded.shape[0]) else v)
                     for k, v in verbatim.items()}

            def score(tag: str, q: torch.Tensor, parts: dict[str, torch.Tensor]) -> None:
                cos = torch.nn.functional.cosine_similarity(wflat, q.flatten(), dim=0).item()
                rel = ((w - q).norm() / wnorm).item()
                raw, comp = zbytes(parts)
                rows.append({"tensor": name, "expert": eidx, "codec": tag, "cos": cos,
                             "rel_fro": rel, "raw_bytes": raw, "zstd_bytes": comp,
                             "bpw": comp * 8 / n})
                log(f"  e{eidx} {tag:<22} cos={cos:.4f} rel={rel:.4f} "
                    f"raw={raw/1e6:.3f}MB zstd={comp/1e6:.3f}MB {comp*8/n:.3f}bpw")

            score("nvfp4_verbatim", w, src_v)

            e = encode_nvfp4(w)
            q = decode_nvfp4(e["weight"], e["weight_scale"], e["weight_amax"], 2688.0)[:, :cols_]
            score("nvfp4_reencode", q, {"codes": e["weight"],
                                        "scale": e["weight_scale"].view(torch.uint8),
                                        "amax": e["weight_amax"]})
            del e, q

            for bits in (2, 3, 4):
                p = enc_intn_g64(w, bits)
                q = dec_intn_g64(p, rows_, cols_)
                packed = pack_intn(p)
                score(f"int{bits}_g64", q, packed)
                for rank in (16, 32):
                    rp = encode_residual((w - q).cpu(), rank)
                    qr = q + apply_residual(rp)
                    score(f"int{bits}_g64+res{rank}", qr, {**packed, **{k: v for k, v in rp.items() if k != "res_rank"}})
                del p, q, packed

            for rot in (False, True):
                if rot and cols_ % 512 != 0:
                    continue  # Hadamard-512 rotation needs a multiple of 512 columns
                p = enc_ptq1(w, rotate=rot)
                q = dec_ptq1(p, rot, cols_)
                tag = f"ptq1{'_rot' if rot else ''}"
                score(tag, q, p)
                for rank in (16, 32):
                    rp = encode_residual((w - q).cpu(), rank)
                    score(f"{tag}+res{rank}", q + apply_residual(rp),
                          {**p, **{k: v for k, v in rp.items() if k != "res_rank"}})
                del p, q

            p, split, _ = decompose_matrix(w, eff_bit=1.0, use_itq=True, itq_n_iter=50, device=dev)
            rec = reconstruct(p)
            rp = encode_residual((w - rec).cpu(), 32)
            score("littlebit1.0+res32", rec + apply_residual(rp),
                  {**p, **{k: v for k, v in rp.items() if k != "res_rank"}})
            del p, rec, rp
        del decoded

    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "codec_bakeoff.json").write_text(json.dumps(rows, indent=1))

    import collections
    agg: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        agg[r["codec"]].append(r)
    summary = [{"codec": c,
                "cos": sum(r["cos"] for r in rs) / len(rs),
                "rel_fro": sum(r["rel_fro"] for r in rs) / len(rs),
                "zstd_bytes": sum(r["zstd_bytes"] for r in rs) / len(rs),
                "bpw": sum(r["bpw"] for r in rs) / len(rs)}
               for c, rs in agg.items()]
    summary.sort(key=lambda s: s["zstd_bytes"])
    log("=== bake-off (mean over probes, sorted by zstd bytes) ===")
    for s in summary:
        log(f"{s['codec']:<24} cos={s['cos']:.4f} rel={s['rel_fro']:.4f} "
            f"zstd={s['zstd_bytes']/1e6:.3f}MB {s['bpw']:.3f}bpw")
    for target in (0.90, 0.95, 0.97, 0.99, 0.995):
        ok = [s for s in summary if s["cos"] >= target]
        if ok:
            b = min(ok, key=lambda s: s["zstd_bytes"])
            log(f"cheapest at cos>={target}: {b['codec']} cos={b['cos']:.4f} {b['bpw']:.3f}bpw")
    (WORK / "codec_bakeoff_summary.json").write_text(json.dumps(summary, indent=1))
    log("BAKEOFF_DONE")


if __name__ == "__main__":
    main()
