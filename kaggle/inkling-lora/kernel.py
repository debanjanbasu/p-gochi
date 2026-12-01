"""Kaggle kernel: train a system-1 LoRA adapter on the compressed
Inkling-2-Mini (v4) model.  See kaggle/inkling-lora/ in the repo.
"""

import sys as _sys, types as _types
# Register the inlined modules under their real names so `import v4_artifact`
# and `import train_lora` inside the driver resolve to this file.
_sys.modules.setdefault("train_lora", _sys.modules[__name__])
_sys.modules.setdefault("v4_artifact", _sys.modules[__name__])

# ---- inlined v4_artifact.py ----
"""Load the v4 hybrid artifact (zstd-compressed safetensors shards) into a
transformers Inkling2Loop skeleton, without ever materializing the dense
expert stack.

Verified against the Rust engine (gochi-engine/src) and the compressor
(kaggle/inkling-compress-v4):

  * dense 2-D NVFP4 matrices: `W = fp4(codes) * e4m3(scale)[per 16 cols] * (amax/denom)`.
    Confirmed: cos(artifact, source bf16) = 0.99575 on layers.0.attn.wq_du.
  * experts: per-expert intN affine (group 64): `W = code*scale + bias`, codes
    bit-packed LSB-first per row (same packing as quantize.enc_intn).
  * w13 rows are INTERLEAVED gate/up: row 2j = gate[j], row 2j+1 = up[j]
    (gochi-engine load_artifact.rs BankExperts::gate_up).  This matches HF's
    `gate_up.chunk(2, dim=-1)` only if the HF weight is stored chunked; the
    artifact stores interleaved rows, so the custom forward deinterleaves
    by row parity, NOT by chunk.
  * expert nonlinearity is Inkling2LoopSoftcappedSwiGLU:
    `softcap(gate,4) * sigmoid(gate) * softcap(up,25)` — sigmoid sees the RAW
    gate.  Reuses the HF module's own act_fn, so it cannot drift.
  * HF expert forward signature is
    `forward(hidden_states, top_k_index, top_k_weights)`; the custom forward
    keeps that exact signature and only replaces the weight lookup.
"""

import json
import os
import struct
from pathlib import Path

import torch
import zstandard as zstd

_FP4 = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=torch.float32)


def _e4m3_table() -> torch.Tensor:
    t = torch.zeros(256, dtype=torch.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = s * (m / 8.0) * 2.0 ** -6
        elif e == 0xF and m == 0x7:
            v = float("nan")
        else:
            v = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
        t[b] = v
    return t


_E4M3: torch.Tensor | None = None


def e4m3_decode(x_u8: torch.Tensor) -> torch.Tensor:
    global _E4M3
    if _E4M3 is None:
        _E4M3 = _e4m3_table()
    return _E4M3[x_u8.long().cpu()]


class ShardReader:
    """Decompress one zstd safetensors shard once, then serve tensors as
    zero-copy-ish views into the buffer."""

    _DTYPES = {
        "U8": torch.uint8, "I32": torch.int32, "F16": torch.float16,
        "BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.uint8,
        "I64": torch.int64, "BOOL": torch.bool,
    }

    def __init__(self, path: str | Path, cache_dir: str | Path | None = None):
        self.path = Path(path)
        # Decompress to a cache file (mmap'd) instead of holding the whole
        # shard in RAM: shards are up to ~4 GB uncompressed and we have ~30 GB.
        import tempfile
        if cache_dir is None:
            cache_dir = Path(tempfile.gettempdir()) / "lb_v4_shards"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / (self.path.name + ".raw")
        if not cached.is_file() or cached.stat().st_size == 0:
            dctx = zstd.ZstdDecompressor()
            # A shard compressed WITH a zstd dictionary needs that same
            # dictionary to decompress.  The compressor writes it as
            # `zstd.dict` next to the shards, so look for it there.  The
            # file holds the RAW dictionary bytes; python-zstandard wants a
            # ZstdCompressionDict object built from them.
            dict_path = self.path.parent / "zstd.dict"
            if dict_path.is_file():
                dctx = zstd.ZstdDecompressor(
                    dict_data=zstd.ZstdCompressionDict(dict_path.read_bytes()))
            with open(self.path, "rb") as f, open(str(cached) + ".tmp", "wb") as w:
                with dctx.stream_reader(f) as r:
                    while True:
                        chunk = r.read(1 << 24)
                        if not chunk:
                            break
                        w.write(chunk)
            os.replace(str(cached) + ".tmp", str(cached))
        import mmap
        f = open(str(cached), "rb")
        self._file = f
        self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = self.map  # memoryview-like
        hlen = struct.unpack("<Q", bytes(self.buf[:8]))[0]
        self.header = json.loads(bytes(self.buf[8 : 8 + hlen]))
        self.header.pop("__metadata__", None)
        self.data_off = 8 + hlen

    def has(self, name: str) -> bool:
        return name in self.header

    def tensor(self, name: str) -> torch.Tensor:
        e = self.header[name]
        a, b = e["data_offsets"]
        raw = bytes(self.buf[self.data_off + a : self.data_off + b])
        dt = self._DTYPES[e["dtype"]]
        t = torch.frombuffer(bytearray(raw), dtype=dt)
        return t.reshape(e["shape"]).clone()


def open_artifact(artifact_dir: str | Path) -> dict[str, ShardReader]:
    artifact_dir = Path(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)
    out = {}
    for shard in sorted(set(wm.values())):
        p = artifact_dir / shard
        if p.is_file():
            out[shard] = ShardReader(p)
    return out


def decode_nvfp4_dense(codes_u8: torch.Tensor, scale_f8: torch.Tensor,
                       amax: torch.Tensor | None, denom: torch.Tensor | None,
                       rows: int, cols: int) -> torch.Tensor:
    half = codes_u8.reshape(rows, -1)
    lo = (half & 0x0F).long()
    hi = (half >> 4).long()
    codes = torch.stack([lo, hi], dim=-1).reshape(rows, cols)
    vals = _FP4[codes]
    sc = e4m3_decode(scale_f8.reshape(rows, -1).reshape(-1).to(torch.uint8)).reshape(rows, -1)
    sc = sc.repeat_interleave(16, dim=1)[:, :cols]
    w = vals * sc
    if amax is not None and denom is not None:
        scale = (amax.reshape(-1)[0] / denom.reshape(-1)[0].float().clamp_min(1e-12)).float()
        w = w * scale
    return w.to(torch.float32)


def unpack_intn_rows(codes_u8: torch.Tensor, bits: int, rows: int, cols: int) -> torch.Tensor:
    """Vectorized LSB-first bit unpack of a [rows, row_bytes] code buffer to
    uint8 codes [rows, cols].  Same packing as quantize.enc_intn."""
    row_bytes = codes_u8.shape[1]
    b = codes_u8.reshape(rows, row_bytes).to(torch.int64)
    dev = b.device
    # Build a per-byte bit matrix: bits[b, k] = (byte >> k) & 1
    ks = torch.arange(8, device=dev)
    bitmat = ((b.unsqueeze(-1) >> ks) & 1)  # [rows, row_bytes, 8]
    flat_bits = bitmat.reshape(rows, row_bytes * 8)  # bit index = byte*8 + k
    idx = torch.arange(cols, device=dev) * bits
    byte0 = idx // 8
    sh = idx % 8
    v = torch.zeros(rows, cols, dtype=torch.int64, device=dev)
    for off in range(bits):
        bit_pos = byte0 * 8 + sh + off
        bit_pos = bit_pos.clamp(max=row_bytes * 8 - 1)
        v |= flat_bits.gather(1, bit_pos.unsqueeze(0).expand(rows, cols)) << off
    return (v & ((1 << bits) - 1)).to(torch.uint8)


def decode_intn_expert(codes_u8: torch.Tensor, scale_f16: torch.Tensor,
                       bias_f16: torch.Tensor, bits: int,
                       rows: int, cols: int,
                       layout: str = "packed",
                       group: int | None = None) -> torch.Tensor:
    """Decode an affine intN expert matrix.

    `layout='packed'` is the v4 layout (LSB-first bit-packed, group 64).
    `layout='byte'` is the v5 layout (one code per byte, group 128).  The
    two decode to IDENTICAL values for the same logical codes; only the
    stored bytes differ.

    `group` is the number of values per affine scale/bias group.  It is
    stored in the artifact's `<bank>.expert_meta` tensor; pass it when the
    artifact is available, otherwise the per-layout defaults apply.  The
    defaults are only correct for the recipes that produced them.
    """
    if layout == "byte":
        codes = codes_u8.reshape(rows, cols).to(torch.float32)
        group = 128 if group is None else group
    elif layout == "packed":
        codes = unpack_intn_rows(codes_u8, bits, rows, cols).to(torch.float32)
        group = 64 if group is None else group
    else:
        raise ValueError(f"unknown intN layout {layout!r}")
    groups = cols // group
    sc = scale_f16.reshape(rows, groups).to(torch.float32).repeat_interleave(group, dim=1)
    bs = bias_f16.reshape(rows, groups).to(torch.float32).repeat_interleave(group, dim=1)
    return codes * sc + bs


def artifact_to_hf(name: str) -> str:
    """Map an artifact tensor base name to the HF param path.

    Covers dense NVFP4 matrices, the router, verbatim norms/convs/scales,
    block-mix queries, embed/unembed.
    """
    n = name
    if n.startswith("model.llm."):
        n = "model.language_model." + n[len("model.llm."):]
    # Do NOT blanket-replace ".attn." here: controllers.attn.* must stay
    # distinct from self_attn.*.  Only replace the attention block ".attn.".
    n = n.replace(".self_attn.", ".self_attn.")  # no-op guard
    import re as _re1
    n = _re1.sub(r"\.attn\.(?=(k_sconv|v_sconv|wo_ud|wq_du|wk_dv|wv_dv|gate_attn|wr_du|attn_sink_proj|q_l2_clip|rel_l2_clip|rel_logits_proj))", ".self_attn.", n)
    mapping = {
        ".wq_du.weight": ".q_proj.linear.weight",
        ".wk_dv.weight": ".k_proj.linear.weight",
        ".wv_dv.weight": ".v_proj.linear.weight",
        ".wo_ud.weight": ".o_proj.linear.weight",
        ".gate_attn.weight": ".o_proj.gate_proj.weight",
        ".wr_du.weight": ".relative_position_bias.linear.weight",
        ".attn_sink_proj.weight": ".sink_proj.weight",
        ".q_l2_clip.scale": ".q_proj.norm.scale",
        ".rel_l2_clip.scale": ".relative_position_bias.norm.scale",
        ".rel_logits_proj.proj": ".relative_position_bias.proj",
        ".k_sconv.weight": ".k_proj.sconv.conv1d.weight",
        ".v_sconv.weight": ".v_proj.sconv.conv1d.weight",
        ".attn_sconv.weight": ".post_attention_convolution.conv1d.weight",
        ".mlp_sconv.weight": ".post_mlp_convolution.conv1d.weight",
        ".attn_norm.weight": ".input_layernorm.weight",
        ".mlp_norm.weight": ".post_attention_layernorm.weight",
        ".mlp.gate.bias": ".mlp.gate.e_score_correction_bias",
        ".q_input_norm.weight": ".self_attn.q_proj.norm.weight",
        ".k_input_norm.weight": ".k_input_layernorm.weight",
        ".q_input_norm.weight": ".q_input_layernorm.weight",
        ".v_input_norm.weight": ".v_input_layernorm.weight",
        ".mlp_input_norm.weight": ".mlp_input_layernorm.weight",
        ".v_input_norm.weight": ".v_input_layernorm.weight",
        ".mlp_input_norm.weight": ".mlp_input_layernorm.weight",
    }
    # message gates (core layers 6..17): controllers.<x>.* -> <x>_message_gate.*
    import re as _re0
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.controllers\.(attn|[qkv])\.(gain|forget|down)_weight(\.weight)?$", n)
    if m:
        layer, x, kind = m.group(1), m.group(2), m.group(3)
        proj = {"gain": "message_gate_proj", "forget": "forget_gate_proj", "down": "down_proj"}[kind]
        gate = "q_message_gate" if x == "attn" else f"{x}_message_gate"
        return f"model.language_model.layers.{layer}.{gate}.{proj}.weight"
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.controllers\.mlp\.(gain|forget|down)_weight(\.weight)?$", n)
    if m:
        layer, kind = m.group(1), m.group(2)
        proj = {"gain": "message_gate_proj", "forget": "forget_gate_proj", "down": "down_proj"}[kind]
        return f"model.language_model.layers.{layer}.mlp_message_gate.{proj}.weight"
    # dynamic sconv weights (some layers): ...attn.k_sconv.weight_proj.weight / .static_w
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.self_attn\.([kv])_sconv\.weight_proj(\.weight)?$", n)
    if m:
        layer, kv = m.group(1), m.group(2)
        return f"model.language_model.layers.{layer}.self_attn.{kv}_proj.sconv.weight_proj.weight"
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.self_attn\.([kv])_sconv\.static_w(\.weight)?$", n)
    if m:
        layer, kv = m.group(1), m.group(2)
        return f"model.language_model.layers.{layer}.self_attn.{kv}_proj.sconv.static_weight"
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.post_mlp_convolution\.weight_proj(\.weight)?$", n)
    if m:
        return f"model.language_model.layers.{m.group(1)}.post_mlp_convolution.weight_proj.weight"
    m = _re0.match(r"model\.language_model\.layers\.(\d+)\.post_mlp_convolution\.static_w(\.weight)?$", n)
    if m:
        return f"model.language_model.layers.{m.group(1)}.post_mlp_convolution.static_weight"
    for src, dst in mapping.items():
        if n.endswith(src):
            return n[: -len(src)] + dst
    # dense NVFP4 matrix: artifact stores "<name>.weight.weight"
    if n.endswith(".weight.weight"):
        base = n[: -len(".weight")]  # drop one ".weight"
        if base.endswith(".mlp.gate.weight"):
            return base  # router weight is a raw parameter: ...mlp.gate.weight
        if base.endswith(".embed") or base == "model.language_model.embed":
            return "model.language_model.embed_tokens.weight"
        if base.endswith(".embed.weight"):
            return base.replace(".embed.weight", ".embed_tokens.weight")
        if base.endswith(".unembed") or base.endswith(".unembed.weight"):
            return "lm_head.weight"
        return base + ".weight" if not base.endswith(".weight") else base
    if n.endswith(".embed_norm.weight"):
        return n.replace(".embed_norm.weight", ".embed_tokens.embed_norm.weight")
    if n.endswith(".norm.weight"):
        return n.replace("model.language_model.norm.weight", "model.language_model.norm.weight")
    # block-mix queries: model.llm.attn_res.attn_queries.<i> ->
    # model.language_model.layers.<i>.attention_input.query (i in 0..22) etc.
    import re as _re
    m = _re.match(r"model\.language_model\.attn_res\.(attn|mlp)_queries\.(\d+)$", n)
    if m:
        kind, idx = m.group(1), int(m.group(2))
        mod = "attention_input" if kind == "attn" else "mlp_input"
        # attn_queries.<i> are listed in order over the layers that HAVE an
        # attention_input (layers 1..23); mlp_queries.<i> is layer i directly.
        if kind == "attn":
            layer = idx + 1
        else:
            layer = idx
        return f"model.language_model.layers.{layer}.{mod}.query"
    m = _re.match(r"model\.language_model\.attn_res\.output_query$", n)
    if m:
        return "model.language_model.final_input.query"
    # middle_cycle_cross_pass_queries [24, 2304] are the per-layer loop
    # queries; HF flattens them into message_input.query [12, 4, 2304] where
    # 12 = loop layers (6..17) and 4 = (q, k, v, mlp).  The kv queries are the
    # k/v slices; HF stores only the combined `query`.  We install the q slice
    # into message_input.query and drop kv (HF recomputes kv from q? no —
    # message_input has only `query`; the kv_queries artifact tensor maps to
    # the same parameter's k/v slices, installed in load_dense_weights by
    # reshape).
    m = _re.match(r"model\.language_model\.middle_cycle_cross_pass_(kv_)?queries$", n)
    if m:
        return "model.language_model.message_input.query"
    if n == "model.language_model.embed" or n.endswith(".embed.weight") or n.endswith(".embed"):
        return "model.language_model.embed_tokens.weight"
    if n.endswith(".unembed") or n.endswith(".unembed.weight"):
        return "lm_head.weight"
    return n


def load_dense_weights(model: torch.nn.Module, artifact_dir: str | Path,
                       include_prefix: str = "model.llm.", device=None) -> dict[str, int]:
    """Dequantize every dense 2-D matrix of the text stack into the (meta)
    model skeleton, one matrix at a time.  Experts are left for
    install_expert_decoders."""
    artifact_dir = Path(artifact_dir)
    shards = open_artifact(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)
    stats = {"dense_installed": 0, "skipped": 0}
    params = dict(model.named_parameters())
    # NVFP4 dense matrices are stored as "<name>.weight.weight"; the logical
    # matrix name is "<name>.weight" (strip exactly one ".weight").
    dense_names = sorted({k[: -len(".weight")] for k in wm if k.endswith(".weight.weight")})
    for name in dense_names:
        if not name.startswith(include_prefix):
            continue
        hf = artifact_to_hf(name)
        if hf not in params:
            stats["skipped"] += 1
            continue
        # aux keys live next to the codes under the same "<name>.weight.*" prefix
        codes_key = name + ".weight"
        scale_key = name + ".weight_scale"
        amax_key = name + ".weight_amax"
        denom_key = name + ".weight_denom"
        shard = shards[wm[codes_key]]
        codes = shard.tensor(codes_key)
        scale = shard.tensor(scale_key) if shard.has(scale_key) else None
        amax = shard.tensor(amax_key) if shard.has(amax_key) else None
        denom = shard.tensor(denom_key) if shard.has(denom_key) else None
        rows, cols = codes.shape[0], codes.shape[1] * 2
        w = decode_nvfp4_dense(codes, scale, amax, denom, rows, cols)
        param = params[hf]
        if param.is_meta:
            new = torch.empty(param.shape, dtype=torch.float32)
            parent_path, _, attr = hf.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, attr, torch.nn.Parameter(new, requires_grad=False))
            params = dict(model.named_parameters())
            param = params[hf]
        # lm_head is tied to a smaller vocab in HF (200058 vs the artifact's
        # 201024 rows); copy the shared prefix and leave the rest zero.
        dst = param.dtype
        if w.shape[0] > param.shape[0] and hf == "lm_head.weight":
            w = w[: param.shape[0]]
        if device is not None:
            param.data = w.to(device=device, dtype=dst).clone()
        else:
            param.data.copy_(w.to(dst))
        stats["dense_installed"] += 1
    # verbatim tensors (norms, biases, scales, convs) stored raw
    buffers = dict(model.named_buffers())
    for name, shard_name in wm.items():
        # skip NVFP4 dense payload keys: "<m>.weight.weight" and its aux tensors
        if name.endswith(".weight.weight") or name.endswith(".weight.weight_scale") \
           or name.endswith(".weight.weight_amax") or name.endswith(".weight.weight_denom"):
            continue
        # dynamic-sconv weight_proj payloads are NVFP4 too: "<m>.weight" + "<m>_scale".
        if name.endswith(".weight") and (name + "_scale") in wm:
            base = name  # e.g. model.llm.layers.11.attn.k_sconv.weight_proj.weight
            shard = shards[wm[name]]
            codes = shard.tensor(name)
            scale = shard.tensor(name + "_scale")
            amax = shard.tensor(name + "_amax") if (name + "_amax") in wm and shard.has(name + "_amax") else None
            denom = shard.tensor(name + "_denom") if (name + "_denom") in wm and shard.has(name + "_denom") else None
            rows, cols = codes.shape[0], codes.shape[1] * 2
            w = decode_nvfp4_dense(codes, scale, amax, denom, rows, cols)
            hf = artifact_to_hf(base)
            params = dict(model.named_parameters())
            if hf not in params:
                stats["skipped"] += 1
                continue
            param = params[hf]
            if param.is_meta:
                new = torch.empty(param.shape, dtype=torch.float32)
                parent_path, _, attr = hf.rpartition(".")
                parent = model.get_submodule(parent_path) if parent_path else model
                setattr(parent, attr, torch.nn.Parameter(new, requires_grad=False))
                param = dict(model.named_parameters())[hf]
            param.data.copy_(w.to(param.dtype))
            stats["dense_installed"] += 1
            continue
        if "middle_cycle_cross_pass" in name:
            continue  # installed jointly in install_message_input
        if not name.startswith(include_prefix):
            continue
        if ".attn_res." in name or "queries" in name or "cross_pass" in name:
            pass  # handled below via artifact_to_hf
        hf = artifact_to_hf(name)
        shard = shards[shard_name]
        t = shard.tensor(name)
        target = None
        if hf in params:
            target = params[hf]
        elif hf in buffers:
            target = buffers[hf]
        if target is None:
            stats["skipped"] += 1
            continue
        is_meta = getattr(target, "is_meta", False)
        if is_meta:
            new = torch.empty(target.shape, dtype=torch.float32)
            parent_path, _, attr = hf.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            if hf in buffers:
                parent.register_buffer(attr, new)
            else:
                setattr(parent, attr, torch.nn.Parameter(new, requires_grad=False))
            params = dict(model.named_parameters())
            buffers = dict(model.named_buffers())
            target = params[hf] if hf in params else (buffers[hf] if hf in buffers else None)
        if t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int64):
            target.data = t.to(target.dtype).clone()
            stats["dense_installed"] += 1
        else:
            stats["skipped"] += 1
    install_message_input(model, artifact_dir)
    return stats


class ExpertCodecs:
    def __init__(self, shard: ShardReader, bank: str, n_experts: int):
        self.shard = shard
        self.bank = bank
        self.n = n_experts
        self.codecs = shard.tensor(bank + ".expert_codecs").numpy().tolist()
        # v5 stores `<bank>.expert_meta` = [layout id, group size]; v4 and
        # earlier have no such tensor and are packed/group-64.
        self.layout = "packed"
        self.group: int | None = None
        try:
            meta = shard.tensor(bank + ".expert_meta").numpy().reshape(-1).tolist()
        except Exception:
            meta = []
        if len(meta) >= 1:
            if int(meta[0]) == 1:
                self.layout = "byte"
            elif int(meta[0]) != 0:
                raise ValueError(f"{bank}: unknown intN code layout {meta[0]}")
        if len(meta) >= 2:
            self.group = int(meta[1])

    def decode(self, e: int, rows: int, cols: int, device=None) -> torch.Tensor:
        bits = int(self.codecs[e])
        codes = self.shard.tensor(f"{self.bank}.expert{e:04d}.codes")
        scale = self.shard.tensor(f"{self.bank}.expert{e:04d}.scale")
        bias = self.shard.tensor(f"{self.bank}.expert{e:04d}.bias")
        if device is not None and device != "cpu":
            # Upload the tiny payload and decode on the GPU: ~100x faster than
            # the CPU bit-unpack.
            codes = codes.to(device, non_blocking=True)
            scale = scale.to(device, non_blocking=True)
            bias = bias.to(device, non_blocking=True)
            w = decode_intn_expert(codes, scale, bias, bits, rows, cols,
                                   self.layout, self.group)
            return w.to(torch.bfloat16)
        w = decode_intn_expert(codes, scale, bias, bits, rows, cols,
                               self.layout, self.group)
        return w.to(device) if device is not None else w


def install_expert_decoders(model: torch.nn.Module, artifact_dir: str | Path) -> dict:
    """Patch every HF Inkling2LoopExperts module's forward to decode routed
    experts on demand from the v4 packed codes.

    Keeps the HF signature forward(hidden_states, top_k_index, top_k_weights)
    and the HF module's own act_fn (softcapped SwiGLU), so the nonlinearity
    cannot drift from the reference.  w13 rows are deinterleaved by parity
    (gate = rows 0,2,4..., up = rows 1,3,5...), matching the engine.
    """
    artifact_dir = Path(artifact_dir)
    shards = open_artifact(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)
    stats = {"experts_patched": 0}
    for layer in range(10_000):
        bank = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
        if bank + ".expert_codecs" not in wm:
            break
        # w13 and w2 live in different shards; pick each bank's own shard.
        bank2 = bank.replace("w13", "w2")
        shard13 = shards[wm[bank + ".expert_codecs"]]
        shard2 = shards[wm[bank2 + ".expert_codecs"]]
        w13 = ExpertCodecs(shard13, bank, 128)
        w2 = ExpertCodecs(shard2, bank2, 128)
        hf_layer = f"model.language_model.layers.{layer}.mlp.experts"
        try:
            mod = model.get_submodule(hf_layer)
        except AttributeError:
            break
        _patch_experts_module(mod, w13, w2)
        stats["experts_patched"] += 1
    return stats


def _patch_experts_module(mod, w13: "ExpertCodecs", w2: "ExpertCodecs") -> None:
    """Vectorized expert forward: decode each *unique* routed expert once per
    call and batch the matmuls over all (token, slot) pairs that use it.

    Per-token Python loops over 2304x2304 decodes are unusably slow for
    training; this groups by expert so each expert is decoded and its three
    matmuls run once as a batched GEMM over the tokens that route to it.
    """
    act_fn = mod.act_fn  # Inkling2LoopSoftcappedSwiGLU
    hidden = mod.hidden_dim
    inter = mod.intermediate_dim
    n_exp = mod.num_experts
    # LRU of decoded experts, resident on the compute device in bf16.  Each
    # expert is 3 * inter * hidden * 2 bytes ≈ 96 MB, so 4 slots ≈ 384 MB per
    # layer module; across 12 layers/GPU ≈ 4.6 GB — fits a 16 GB T4 alongside
    # ~2.6 GB dense + activations.  Decode happens on the compute device:
    # bit-unpack on GPU is ~100x faster than CPU.
    cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    CACHE_MAX = 4

    def get_w(e: int, device):
        hit = cache.get(e)
        if hit is not None:
            return hit
        m13 = w13.decode(e, 2 * inter, hidden, device=device)  # [device] bf16
        gate_w = m13[0::2].contiguous()      # [inter, hidden]
        up_w = m13[1::2].contiguous()        # [inter, hidden]
        down_w = w2.decode(e, hidden, inter, device=device).contiguous()  # [hidden, inter]
        entry = (gate_w, up_w, down_w)
        cache[e] = entry
        if len(cache) > CACHE_MAX:
            oldest = next(iter(cache))
            if oldest != e:
                del cache[oldest]
        return entry

    def forward(hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros(hidden_states.shape[0], hidden,
                            dtype=torch.float32, device=hidden_states.device)
        T, K = top_k_index.shape
        x = hidden_states.to(torch.bfloat16)         # [T, H] bf16 to match the paged experts
        # Group on GPU: one sync per forward instead of T*K syncs.  Keep the
        # ORIGINAL flat indices so token ids survive the compaction.
        j = (top_k_index.reshape(-1) < n_exp).nonzero(as_tuple=False).reshape(-1).to("cpu")
        e_cpu = top_k_index.reshape(-1)[j.to(top_k_index.device)].to("cpu", torch.int64)
        w_cpu = top_k_weights.reshape(-1)[j.to(top_k_weights.device)].detach().to("cpu", torch.float32)
        pairs: dict[int, tuple[list[int], list[float]]] = {}
        for i in range(j.numel()):
            w = float(w_cpu[i])
            if w == 0.0:
                continue
            e = int(e_cpu[i])
            t = int(j[i]) // K
            g = pairs.setdefault(e, ([], []))
            g[0].append(t)
            g[1].append(w)
        groups = pairs
        for e, (toks, ws) in groups.items():
            gate_w, up_w, down_w = get_w(e, x.device)
            # after the matmuls, the bf16 copies are freed when the loop var drops
            xt = x[toks]                                # [n, H]
            gate = xt @ gate_w.T                        # [n, inter]
            up = xt @ up_w.T                            # [n, inter]
            act = act_fn(gate, up)                      # [n, inter] fp32
            y = act @ down_w.T                          # [n, hidden]
            wcol = torch.tensor(ws, dtype=torch.float32, device=x.device).unsqueeze(1)
            final[toks] += wcol * y
        return final.to(hidden_states.dtype)

    mod.forward = forward  # type: ignore[method-assign]


def install_message_input(model: torch.nn.Module, artifact_dir: str | Path) -> None:
    """HF message_input.query is [n_loop, 4, hidden] = (q, k, v, mlp) per loop
    layer.  The artifact stores them as two [2*n_loop, hidden] tensors:
    cross_pass_queries (Q at even rows, MLP at odd) and cross_pass_kv_queries
    (K even, V odd) — same layout as gochi-engine load_artifact.rs."""
    import numpy as _np
    artifact_dir = Path(artifact_dir)
    shards = open_artifact(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)
    q_key = "model.llm.middle_cycle_cross_pass_queries"
    kv_key = "model.llm.middle_cycle_cross_pass_kv_queries"
    q = shards[wm[q_key]].tensor(q_key).to(torch.float32)
    kv = shards[wm[kv_key]].tensor(kv_key).to(torch.float32)
    n_loop = q.shape[0] // 2
    out = torch.zeros(n_loop, 4, q.shape[1], dtype=torch.float32)
    out[:, 0] = q[0::2]    # Q
    out[:, 3] = q[1::2]    # MLP
    out[:, 1] = kv[0::2]   # K
    out[:, 2] = kv[1::2]   # V
    params = dict(model.named_parameters())
    p = params["model.language_model.message_input.query"]
    if p.is_meta:
        new = torch.empty(p.shape, dtype=torch.float32)
        parent = model.get_submodule("model.language_model.message_input")
        parent.query = torch.nn.Parameter(new, requires_grad=False)
        p = dict(model.named_parameters())["model.language_model.message_input.query"]
    p.data.copy_(out.to(p.dtype))


def finalize_dtypes(model: torch.nn.Module) -> None:
    """HF declares router weights and message-gate projections float32 and
    runs routing/gates in fp32; restore that after any whole-model bf16 cast."""
    for n, p in model.named_parameters():
        if n.endswith(".mlp.gate.weight") or "_message_gate." in n:
            p.data = p.data.float()
    for n, b in model.named_buffers():
        if n.endswith(".mlp.gate.e_score_correction_bias"):
            b.data = b.data.float()


def materialize_expert_placeholders(model: torch.nn.Module) -> None:
    """No-op marker: HF expert weight params (gate_up_proj/down_proj,
    [E,out,in] each) are NEVER read because the custom forward decodes from
    the artifact.  Keep them on the meta device and never call .to() on them
    — materializing zeros would allocate ~98 GB fp32 across 24 layers."""
    pass

# ---- inlined train_lora.py (entry renamed to train_main) ----
"""Train a system-1 LoRA adapter for the compressed Inkling-2-Mini artifact.

The adapter targets the **dense attention projections** of the text model —
the modules the Rust engine's `LoraSlot` mapping understands.  MoE experts
stay frozen at their source quantization (they dominate the parameter count
and are not LoRA targets here).

Output format is the `gochi-lora-v1` contract consumed by
`gochi-engine/src/lora.rs`:

  <out>/adapter.json         manifest (format, base_model, alpha, r, targets[])
  <out>/adapter.safetensors  F32 tensors `lora.<module>.lora_a` [rank, in]
                             and `lora.<module>.lora_b` [out, rank]

Manifest `targets[].tensor` uses **source-model** names
(`model.llm.layers.<L>.attn.wq_du.weight`), which the engine maps to its
slots; safetensors keys use `lora.*` to avoid colliding with the base model.

HF module path -> source tensor name mapping (transformers 5.24 Inkling2Loop):
  layers.<L>.self_attn.q_proj.linear   -> model.llm.layers.<L>.attn.wq_du.weight
  layers.<L>.self_attn.k_proj.linear   -> model.llm.layers.<L>.attn.wk_dv.weight
  layers.<L>.self_attn.v_proj.linear   -> model.llm.layers.<L>.attn.wv_dv.weight
  layers.<L>.self_attn.o_proj.linear   -> model.llm.layers.<L>.attn.wo_ud.weight
  layers.<L>.self_attn.o_proj.gate_proj-> model.llm.layers.<L>.attn.gate_attn.weight
  layers.<L>.self_attn.relative_position_bias.linear -> ...attn.wr_du.weight
  layers.<L>.mlp.gate.linear           -> model.llm.layers.<L>.mlp.gate.weight

Usage:
    python train_lora.py --model /tmp/inkling_probe_src --out /tmp/lora_out \
        --rank 16 --alpha 32 --max-steps 300 --seq-len 512 --corpus jev
    python train_lora.py --dry-run   # local validation: 8 examples, 1 fwd+bwd
"""

import argparse
import json
import random
import time

import torch
from safetensors.torch import save_file

ADAPTER_FORMAT = "gochi-lora-v1"

# hf module suffix (relative to layers.<L>.) -> source tensor suffix
# Each entry: (hf_suffix, source_suffix)
TARGET_MAP = [
    ("self_attn.q_proj.linear", "attn.wq_du.weight"),
    ("self_attn.k_proj.linear", "attn.wk_dv.weight"),
    ("self_attn.v_proj.linear", "attn.wv_dv.weight"),
    ("self_attn.o_proj.linear", "attn.wo_ud.weight"),
    ("self_attn.o_proj.gate_proj", "attn.gate_attn.weight"),
    ("self_attn.relative_position_bias.linear", "attn.wr_du.weight"),
    ("mlp.gate.linear", "mlp.gate.weight"),
]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ---------------------------------------------------------------------------
# SYSTEM-1 (jev) prompt template — canonical.  Must stay byte-identical to
# kaggle/inkling-lora/systemone_template.txt, which gochi-engine's
# examples/serve.rs (POST /v1/systemone) adopts verbatim.  Tokenization uses
# add_special_tokens=False; tok(prompt)+tok(target) == tok(prompt+target)
# holds for this shape (verified on the Inkling-2-Mini tokenizer), so the
# label mask is exact.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are system-1, a fast decision engine. Given a state and a set of "
    "questions, answer every question as a single JSON object and nothing else."
)

SYSTEMONE_TEMPLATE = (
    "<|message_system|><|content_text|>" + SYSTEM_PROMPT + "<|end_message|>\n"
    "<|message_user|><|content_text|>STATE:\n{state}\n\n"
    "QUESTIONS:\n{questions_json}\n\n"
    "Answer with a single JSON object.<|end_message|>\n"
    "<|message_model|><|content_text|>"
)

# ---------------------------------------------------------------------------
# Synthetic jev corpus.  Ticket-style state paragraphs + 2-4 questions per
# example, each noul/choice/score, with a programmatically-built target JSON
# matching the /v1/systemone response contract.
# ---------------------------------------------------------------------------
_STATE_TEMPLATES = [
    "Ticket #{tid}\nCustomer: {name} ({email})\nPlan: {plan}\nIssue: {issue}\nHistory: {history}",
    "Ticket #{tid}\nAccount: {name} <{email}>\nSubscription: {plan} since {since}\nComplaint: {issue}\nPrevious contacts: {history}",
    "Order #{tid}\nCustomer {name} ({email})\nItems: {issue}\nStatus: {history}\nNotes: {plan}",
]
_ISSUES = [
    "charged twice for the monthly subscription",
    "never received the refund promised 10 days ago",
    "package marked delivered but nothing arrived",
    "asking for a dark mode in the mobile app",
    "API rate limit too low for our usage",
    "cannot log in after password reset",
    "invoice shows wrong billing address",
    "asking for an export of all account data",
    "shipping cost doubled at checkout",
    "app crashes when uploading large files",
]
_PLANS = ["free", "pro", "team", "enterprise"]
_HISTORIES = [
    "opened 2 earlier tickets, both resolved",
    "first contact",
    "escalated once before, unresolved",
    "VIP customer since 2021",
    "3 open tickets",
]
_NAMES = ["Ana Petrov", "Jon Smith", "Mei Chen", "Ravi Kumar", "Lucia Gomez", "Tom Becker",
          "Sara Ali", "Dan Novak", "Ivy Zhang", "Omar Farouk"]
_EMAILS = ["ana.petrov@example.com", "jon.smith@example.com", "mei.chen@example.com",
           "ravi.kumar@example.com", "lucia.gomez@example.com", "tom.becker@example.com",
           "sara.ali@example.com", "dan.novak@example.com", "ivy.zhang@example.com",
           "omar.farouk@example.com"]

_NOUL_INSTRUCTIONS = [
    "Should this ticket be escalated to a human agent?",
    "Is the customer eligible for an automatic refund?",
    "Does this state contain a security risk?",
    "Should we offer a discount on the next invoice?",
]
_NOUL_CRITERIA = [
    "Escalate if money is owed, the customer is angry, or the issue is unresolved after 7 days.",
    "Refund if the charge is a duplicate or the service was not delivered.",
    "Security risk if credentials, payment data, or account access are mentioned.",
    "Discount if the customer is on a paid plan and has had 2+ issues this quarter.",
]


_CHOICE_SETS = [
    ("priority", ["low", "medium", "high", "urgent"],
     "Pick the ticket priority.",
     "urgent = security risk or money owed > $100; high = unresolved > 7 days; medium = single issue; low = feature request."),
    ("category", ["billing", "shipping", "bug", "feature_request", "account"],
     "Classify the ticket category.",
     "billing = payment/invoice/refund; shipping = delivery; bug = crash/error; feature_request = new capability; account = login/access."),
    ("sentiment", ["angry", "neutral", "happy"],
     "Rate the customer sentiment.",
     "angry = ALL CAPS, exclamation marks, or words like furious/terrible; happy = thanks/praise; else neutral."),
    ("next_action", ["refund", "reply", "escalate", "close"],
     "Choose the best next action.",
     "refund = money owed; escalate = security/legal; close = resolved/feature request; else reply."),
]
_SCORE_SETS = [
    ("satisfaction", {"1": "angry", "2": "dissatisfied", "3": "neutral", "4": "satisfied", "5": "delighted"},
     "Score the customer satisfaction from 1 to 5.",
     "5 = delighted/thankful, 1 = furious/demanding refund, else in between."),
    ("churn_risk", {"1": "none", "2": "low", "3": "medium", "4": "high", "5": "certain"},
     "Score the churn risk from 1 to 5.",
     "5 = explicit cancellation threat, 1 = loyal long-term customer with a small issue."),
    ("urgency", {"1": "can wait", "2": "this week", "3": "today", "4": "within hours", "5": "immediately"},
     "Score the urgency from 1 to 5.",
     "5 = security incident or large money at stake now; 1 = cosmetic question."),
]


def _round2(x: float) -> float:
    return round(x + 1e-9, 2)


def _sample_noul(rng: random.Random) -> float:
    r = rng.random()
    if r < 0.4:
        return 0.97 if rng.random() < 0.5 else 0.03
    if r < 0.7:
        return 0.5
    return _round2(rng.uniform(0.05, 0.95))


def _sample_choice_probs(rng: random.Random, labels: list[str]) -> dict[str, float]:
    raw = [rng.uniform(0.2, 1.0) for _ in labels]
    if rng.random() < 0.4:  # make one clearly dominant
        raw[rng.randrange(len(labels))] *= 8.0
    tot = sum(raw)
    probs = [_round2(x / tot) for x in raw]
    # fix rounding drift on the last label
    probs[-1] = _round2(1.0 - sum(probs[:-1]))
    return dict(zip(labels, probs))


def _confidence(probs: list[float]) -> float:
    return _round2(max(probs))


def _build_question(rng: random.Random, qtype: str) -> tuple[dict, dict]:
    """Return (question_spec, answer_object) for one question."""
    if qtype == "noul":
        p = _sample_noul(rng)
        q = {"type": "noul",
             "instructions": rng.choice(_NOUL_INSTRUCTIONS),
             "criteria": rng.choice(_NOUL_CRITERIA)}
        a = {"type": "noul", "noul": p,
             "probabilities": {"yes": p, "no": _round2(1.0 - p)},
             "confidence": _confidence([p, _round2(1.0 - p)])}
        return q, a
    if qtype == "choice":
        _, labels, instructions, criteria = rng.choice(_CHOICE_SETS)
        probs = _sample_choice_probs(rng, labels)
        q = {"type": "choice",
             "instructions": instructions + f" One of: {', '.join(labels)}.",
             "criteria": criteria}
        a = {"type": "choice", "choice": max(probs, key=probs.get),
             "probabilities": probs, "confidence": _confidence(list(probs.values()))}
        return q, a
    # score
    _, legend, instructions, criteria = rng.choice(_SCORE_SETS)
    x = rng.choice([1, 2, 3, 4, 5])
    q = {"type": "score", "instructions": instructions, "criteria": criteria}
    a = {"type": "score", "score": x, "legend": legend,
         "confidence": _round2(rng.uniform(0.6, 0.99))}
    return q, a


def _sample_state(rng: random.Random) -> str:
    tpl = rng.choice(_STATE_TEMPLATES)
    return tpl.format(
        tid=rng.randint(1000, 99999),
        name=rng.choice(_NAMES),
        email=rng.choice(_EMAILS),
        plan=rng.choice(_PLANS),
        issue=rng.choice(_ISSUES),
        history=rng.choice(_HISTORIES),
        since=rng.choice(["2021", "2022", "2023", "2024", "2025"]),
    )


def _sample_questions(rng: random.Random) -> tuple[dict, dict]:
    n = rng.randint(2, 4)
    types = rng.sample(["noul", "choice", "score"], k=min(n, 3))
    while len(types) < n:
        types.append(rng.choice(["noul", "choice", "score"]))
    names = ["q1", "q2", "q3", "q4"]
    questions: dict[str, dict] = {}
    answers: dict[str, dict] = {}
    for i, qt in enumerate(types):
        q, a = _build_question(rng, qt)
        questions[names[i]] = q
        answers[names[i]] = a
    return questions, answers


def render_jev_prompt(state: str, questions: dict) -> str:
    """Canonical /v1/systemone prompt (see systemone_template.txt).

    Question names are sorted so the prompt matches the server byte-for-byte:
    the Rust renderer (gochi-engine/src/jev.rs::render_prompt_parts) uses a
    BTreeMap, i.e. sorted names. Each question's own fields keep the trainer's
    order (type, instructions, criteria), which the server also reproduces.
    """
    ordered = {name: questions[name] for name in sorted(questions)}
    return SYSTEMONE_TEMPLATE.format(
        state=state,
        questions_json=json.dumps(ordered, separators=(", ", ": "), ensure_ascii=False),
    )


def render_jev_target(answers: dict) -> str:
    """Canonical /v1/systemone target: the JSON answer object + end token.

    Answers are sorted by question name, matching the prompt's order and the
    server's response ordering.
    """
    ordered = {name: answers[name] for name in sorted(answers)}
    return json.dumps({"answers": ordered}, separators=(", ", ": "), ensure_ascii=False) + "<|end_message|>"


def load_jev_corpus(tokenizer, num_examples: int, seq_len: int, seed: int = 1337):
    """Build (input_ids, labels) pairs; labels are -100 on the prompt part.

    Returns list of (ids: list[int], labels: list[int]) truncated to seq_len.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(num_examples):
        state = _sample_state(rng)
        questions, answers = _sample_questions(rng)
        prompt = render_jev_prompt(state, questions)
        target = render_jev_target(answers)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = tokenizer(target, add_special_tokens=False).input_ids
        # Sanity: concatenation must tokenize identically to the joint string
        # (required for an exact label mask).
        joint = tokenizer(prompt + target, add_special_tokens=False).input_ids
        assert prompt_ids + target_ids == joint, "tokenizer not additive on jev sample"
        ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            labels = labels[:seq_len]
        out.append((ids, labels))
    return out

def load_corpus(name: str, tokenizer, max_samples: int, seq_len: int) -> list[torch.Tensor]:
    if name == "wikitext":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 50][: max_samples * 4]
    else:
        texts = [l.strip() for l in Path(name).read_text().splitlines() if len(l.strip()) > 50]
    blob = "\n\n".join(texts)
    ids = tokenizer(blob, return_tensors="pt").input_ids[0]
    blocks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        blocks.append(ids[i : i + seq_len])
        if len(blocks) >= max_samples:
            break
    return blocks


def _tiny_random_inkling2_loop(vocab_size: int):
    """Construct a tiny random-weights Inkling2LoopForConditionalGeneration on CPU."""
    from transformers.models.inkling2_loop.configuration_inkling2_loop import (
        Inkling2LoopConfig,
        Inkling2LoopTextConfig,
    )
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    tc = Inkling2LoopTextConfig(
        num_hidden_layers=3, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=vocab_size,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, layer_types=["full_attention", "full_attention", "full_attention"],
        conv_kernel_size=4, sconv_kernel_size=4, moe_intermediate_size=32,
        n_routed_experts=2, num_experts_per_tok=1,
        n_layers_per_attn_res_block=1, loop_layer_index_start=1, loop_layer_index_end=2,
        loop_num_passes=1, eos_token_id=vocab_size - 1, pad_token_id=0, bos_token_id=1,
    )
    vc = Inkling2VisionConfig(text_hidden_size=64, hidden_size=32, intermediate_size=64,
                               num_hidden_layers=1, num_attention_heads=2, patch_size=8,
                               num_channels=3, projection_hidden_dim=64)
    cfg = Inkling2LoopConfig(text_config=tc, vision_config=vc, eos_token_id=vocab_size - 1)
    with torch.device("meta"):
        m = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.float32)
    m = m.to_empty(device="cpu")
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.02)
    return m


def dry_run() -> None:
    """--dry-run: build 8 jev examples, verify masking, one fwd+bwd on a tiny model."""
    from transformers import AutoTokenizer
    log("dry-run: loading tokenizer thinkingmachines/Inkling-2-Mini")
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    examples = load_jev_corpus(tok, num_examples=8, seq_len=1024)
    log(f"dry-run: built {len(examples)} examples")
    ids0, labels0 = examples[0]
    n_sup = sum(1 for x in labels0 if x != -100)
    assert n_sup > 0, "no supervised tokens in example 0"
    assert len(ids0) == len(labels0)
    # decode prompt and target of example 0 for eyeballing
    prompt = render_jev_prompt  # noqa: F841 (documentation anchor)
    rng = random.Random(1337)
    state = _sample_state(rng)
    questions, answers = _sample_questions(rng)
    p_str = render_jev_prompt(state, questions)
    t_str = render_jev_target(answers)
    print("=" * 70)
    print("EXAMPLE 0 PROMPT:")
    print(p_str)
    print("-" * 70)
    print("EXAMPLE 0 TARGET:")
    print(t_str)
    print("=" * 70)
    # verify mask alignment on every example
    for ids, labels in examples:
        n = sum(1 for x in labels if x != -100)
        assert n > 0
        assert all(labels[i] == -100 for i in range(len(ids) - n))
    # tiny model fwd+bwd on the full first example
    vocab = len(tok)
    log(f"dry-run: tiny random Inkling2Loop (vocab={vocab}) on cpu, one fwd+bwd")
    model = _tiny_random_inkling2_loop(vocab)
    ids = torch.tensor([ids0], dtype=torch.long)
    labels = torch.tensor([labels0], dtype=torch.long)
    out = model(input_ids=ids, labels=labels, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss), f"loss not finite: {out.loss}"
    log(f"dry-run OK: loss={out.loss.item():.4f}, supervised tokens={n_sup}, seq={len(ids0)}")


def train_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/inkling_probe_src")
    ap.add_argument("--artifact", default="/tmp/v4_artifact/output")
    ap.add_argument("--out", default="/tmp/lora_out")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--corpus", default="jev")
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true",
                    help="local validation: 8 examples, tokenize, one fwd+bwd on a tiny random model; no artifact needed")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    import v4_artifact

    artifact = args.artifact
    log(f"building HF skeleton from {artifact} and installing the v4 compressed weights")
    tok = AutoTokenizer.from_pretrained(artifact)
    cfg = AutoConfig.from_pretrained(artifact)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
    # Best available accelerator, chosen BEFORE loading weights so dense
    # matrices install directly onto the GPU (CUDA > MPS > CPU).
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    log(f"training device: {dev}")
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    # Install dense weights on CPU (avoids a transient full-stack allocation on
    # GPU 0), then shard layers across GPUs below.
    st = v4_artifact.load_dense_weights(model, artifact, device=None)
    # Spread layers across available GPUs: layers 0..n/2-1 on cuda:0, rest cuda:1.
    if n_gpu > 1:
        lm = model.model.language_model
        half = len(lm.layers) // 2
        for i, layer in enumerate(lm.layers):
            d = f"cuda:{0 if i < half else 1}"
            for p in layer.parameters(recurse=True):
                if not p.is_meta:
                    p.data = p.data.to(d)
            for b in layer.buffers(recurse=True):
                if not b.is_meta:
                    b.data = b.data.to(d)
    log(f"dense weights installed: {st}")
    se = v4_artifact.install_expert_decoders(model, artifact)
    log(f"expert decoders installed: {se}")
    # load_dense_weights replaces meta params with real tensors in-place,
    # so do NOT call to_empty() here (it would wipe them). Just cast dtype/device.
    v4_artifact.materialize_expert_placeholders(model)
    # Best available accelerator: CUDA (Kaggle T4/A100) > MPS (Apple Silicon) > CPU.
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    log(f"training device: {dev}")
    # The vision tower stays on meta (text-only training); move only the text
    # stack + head so .to() never sees a meta tensor.
    v4_artifact.finalize_dtypes(model)
    n_layers = model.config.text_config.num_hidden_layers
    if args.layers == "all":
        layer_ids = list(range(n_layers))
    else:
        layer_ids = [int(x) for x in args.layers.split(",")]
    log(f"adapting layers: {layer_ids}")

    # PEFT target module *leaf* names.  PEFT matches by suffix, so use the
    # leaf `linear` / `gate_proj` of the projection wrappers.
    target_leaves = ["linear"]  # q/k/v/o projections (engine LoRA slots)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=list(target_leaves),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    # The artifact-loaded base weights must NOT require grad (frozen, quantized);
    # only the LoRA A/B matrices train. PEFT sets this, but enforce explicitly.
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad_(False)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # After PEFT wraps the model, move EVERY non-meta param/buffer to the
    # training device — this covers dense weights, message gates, verbatim
    # buffers, and the LoRA A/B params PEFT just created.  Meta expert
    # placeholders are skipped (never read by the patched forward).
    for n, p in model.named_parameters():
        if not p.is_meta:
            p.data = p.data.to(device=dev)
    for n, b in model.named_buffers():
        if not b.is_meta:
            b.data = b.data.to(device=dev)

    if args.corpus == "jev":
        pairs = load_jev_corpus(tok, args.max_samples, args.seq_len)
        log(f"corpus: {len(pairs)} jev examples (prompt masked, target supervised)")
    else:
        pairs = [(blk.tolist(), blk.tolist()) for blk in
                 load_corpus(args.corpus, tok, args.max_samples, args.seq_len)]
        log(f"corpus: {len(pairs)} blocks of {args.seq_len} tokens")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    step = 0
    t0 = time.time()
    for ex_ids, ex_labels in pairs:
        if step >= args.max_steps:
            break
        ids = torch.tensor([ex_ids], dtype=torch.long, device=dev)
        labels = torch.tensor([ex_labels], dtype=torch.long, device=dev)
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0:
            log(f"step {step}/{args.max_steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    log(f"training done after {step} steps")

    # ---- export in gochi-lora-v1 format -----------------------------------
    # peft >= 0.14 removed PeftModel.get_peft_model_state_dict; the
    # module-level helper is the stable entry point (and falls back fine on
    # older versions).
    from peft.utils.save_and_load import get_peft_model_state_dict
    state = get_peft_model_state_dict(model)
    # state keys look like: base_model.model.model.llm.layers.6.self_attn.q_proj.linear.lora_A.weight
    tensors: dict[str, torch.Tensor] = {}
    targets: list[dict] = []
    for key, t in state.items():
        m = key
        for pre in ("base_model.model.", "base_model."):
            if m.startswith(pre):
                m = m[len(pre):]
                break
        assert m.endswith(".lora_A.weight") or m.endswith(".lora_B.weight"), m
        kind = "lora_a" if m.endswith("lora_A.weight") else "lora_b"
        module = m[: -len(".lora_A.weight")]
        # module like: model.llm.layers.6.self_attn.q_proj.linear
        mm = re_match = module
        layer = None
        if "layers." in mm:
            layer = int(mm.split("layers.", 1)[1].split(".", 1)[0])
        if layer is not None and layer not in layer_ids:
            continue
        # map hf module -> source tensor
        rel = mm.split("layers.", 1)[1] if "layers." in mm else ""
        rel = rel.split(".", 1)[1] if "." in rel else rel  # drop layer id
        src_suffix = None
        for hf_suf, src_suf in TARGET_MAP:
            if rel == hf_suf or rel.endswith("." + hf_suf):
                src_suffix = src_suf
                break
        if src_suffix is None:
            continue
        src_tensor = f"model.llm.layers.{layer}.{src_suffix}"
        safe = "lora." + module.replace(".", "_") + f".{kind}"
        tensors[safe] = t.detach().to(torch.float32).contiguous()
        targets.append((src_tensor, kind, safe, t.shape))
    # pair a/b per source tensor
    by_src: dict[str, dict] = {}
    for src_tensor, kind, safe, shape in targets:
        e = by_src.setdefault(src_tensor, {"tensor": src_tensor, "alpha": args.alpha})
        if kind == "lora_a":
            e["rank"], e["in_features"] = int(shape[0]), int(shape[1])
            e["lora_a"] = safe
        else:
            e["out_features"], e["rank_b"] = int(shape[0]), int(shape[1])
            e["lora_b"] = safe
    manifest_targets = []
    for src_tensor, e in sorted(by_src.items()):
        rank = e.get("rank", e.get("rank_b"))
        manifest_targets.append({
            "tensor": src_tensor,
            "rank": int(rank),
            "alpha": float(args.alpha),
            "lora_a": e["lora_a"],
            "lora_b": e["lora_b"],
        })
    manifest = {
        "format": ADAPTER_FORMAT,
        "base_model": "thinkingmachines/Inkling-2-Mini (v4 compressed artifact)",
        "alpha": float(args.alpha),
        "r": int(args.rank),
        "targets": manifest_targets,
    }
    keep = {t["lora_a"] for t in manifest_targets} | {t["lora_b"] for t in manifest_targets}
    (out / "adapter.json").write_text(json.dumps(manifest, indent=1))
    save_file({k: v for k, v in tensors.items() if k in keep}, str(out / "adapter.safetensors"))
    nbytes = sum(v.numel() * 4 for k, v in tensors.items() if k in keep)
    log(f"wrote {out}/adapter.json ({len(manifest_targets)} targets) "
        f"and adapter.safetensors ({nbytes / 1e6:.1f} MB f32)")




# ---- inlined kernel_driver.py ----
"""Kaggle kernel (2x T4): train a system-1 LoRA adapter on the **compressed**
Inkling-2-Mini v4 artifact and emit it in the gochi-lora-v1 format.

The base model is built from the published v4 dataset
(/kaggle/input/littlebit2-inkling2mini-v4) via v4_artifact.py: HF meta skeleton
+ dequantized dense NVFP4 weights + on-demand intN expert decoders.  The HF
source checkpoint is never downloaded or loaded, so the modelopt-quantization
backprop problem does not apply.  LoRA (rank r, alpha) is attached to the
attention projection `linear` modules; only those train.

GPU: the text stack + lm_head move to cuda (device_map balance across 2 T4s);
the vision tower stays on meta (text-only).  Experts decode on the fly on GPU.

Outputs to /kaggle/working/output:
  adapter.json, adapter.safetensors, train_log.json
"""

import json
import os
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"
# Kaggle mounts dataset_sources under /kaggle/input/<slug>
def find_artifact() -> Path:
    """Locate the v4 dataset anywhere under /kaggle/input (Kaggle nests dataset
    contents, e.g. /kaggle/input/<slug>/output/... or deeper)."""
    base = Path(os.environ.get("LB_ARTIFACT", ""))
    if base and (base / "config.json").is_file():
        return base
    inp = Path("/kaggle/input")
    if inp.is_dir():
        for d in sorted(inp.rglob("config.json")):
            parent = d.parent
            if (parent / "manifest.json").is_file() or (parent / "model.safetensors.index.json").is_file():
                return parent
        # looser: any dir with config.json + a hybrid shard
        for d in sorted(inp.rglob("config.json")):
            if any((d.parent).glob("hybrid-*.safetensors.zst")):
                return d.parent
    raise SystemExit("v4 artifact dataset not found under /kaggle/input; list /kaggle/input to debug")


ARTIFACT = find_artifact()


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup_stack() -> None:
    """Install the exact transformers that has `inkling2_loop`, and make the
    import robust: Kaggle's python3.13 image may refuse transformers 5.24.1
    (it predates 3.13 support), so if the pinned install fails or the module
    is still missing, vendor the single modeling file from the local checkout
    (it is self-contained) into a shim package."""
    import subprocess
    log("installing the ML stack (transformers==5.24.1 first)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers==5.24.1", "accelerate", "peft==0.22.0", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("pinned transformers install failed; falling back to unpinned:")
        log(r.stderr[-500:])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers", "accelerate", "peft==0.22.0", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       check=True)
    try:
        import transformers  # noqa: F401
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: F401
            Inkling2LoopForConditionalGeneration,
        )
        log(f"inkling2_loop import OK (transformers {transformers.__version__})")
    except Exception as e:
        log(f"inkling2_loop still missing ({e}); vendoring the modeling file")
        _vendor_inkling2_loop()
    # PEFT 5.x dispatches to torchao if it is installed; Kaggle ships an
    # incompatible torchao 0.10.0 that makes is_torchao_available() raise.
    # torchao is not needed for plain nn.Linear LoRA targets — remove it.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                   capture_output=True)
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count()}")


def _vendor_inkling2_loop() -> None:
    """Copy the local modeling_inkling2_loop.py (+ its config) into the
    installed transformers package so `transformers.models.inkling2_loop`
    resolves.  The file is self-contained (imports only from transformers)."""
    import importlib.util
    import transformers
    import shutil
    here = Path(__file__).resolve().parent
    # the repo's venv has transformers 5.24.1 with the file; but on Kaggle we
    # don't have the repo.  Instead, fetch the file from the pinned GitHub tag.
    import urllib.request
    base = "https://raw.githubusercontent.com/huggingface/transformers/v5.24.1/src/transformers/models/inkling2_loop/"
    pkg = Path(transformers.__file__).resolve().parent / "models" / "inkling2_loop"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "from .modeling_inkling2_loop import *\nfrom .configuration_inkling2_loop import *\n")
    for fn in ("modeling_inkling2_loop.py", "configuration_inkling2_loop.py"):
        urllib.request.urlretrieve(base + fn, pkg / fn)
    # register in models/__init__ lazily: transformers uses lazy module loading,
    # so dropping the package dir is enough for `from transformers.models.X import Y`.
    log(f"vendored inkling2_loop into {pkg}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    if not (ARTIFACT / "config.json").is_file():
        raise SystemExit(f"v4 artifact not found at {ARTIFACT}")
    log(f"v4 artifact at {ARTIFACT}")

    sys.argv = [
        "train_lora.py",
        "--artifact", str(ARTIFACT),
        "--out", str(OUT),
        "--rank", os.environ.get("LB_RANK", "16"),
        "--alpha", os.environ.get("LB_ALPHA", "32"),
        "--max-steps", os.environ.get("LB_STEPS", "300"),
        "--seq-len", os.environ.get("LB_SEQ", "512"),
        "--lr", os.environ.get("LB_LR", "1e-4"),
        "--corpus", os.environ.get("LB_CORPUS", "jev"),
        "--max-samples", os.environ.get("LB_SAMPLES", "2048"),
        "--layers", os.environ.get("LB_LAYERS", "all"),
    ]
    log(f"training: {' '.join(sys.argv[1:])}")
    train_main()  # inlined from train_lora.py

    log("done")
    for f in sorted(OUT.iterdir()):
        log(f"  {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()
