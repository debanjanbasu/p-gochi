"""Kaggle kernel: evaluate the published v5 hybrid Inkling-2-Mini
artifact (byte-per-code expert layout).
See kaggle/inkling-eval-v5/ in the repo.
"""

import sys as _sys
# `import v4_artifact` inside the driver resolves to this file.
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

# ---- inlined eval_driver_v5.py ----
"""Kaggle kernel: evaluate the published **v5 hybrid** Inkling-2-Mini artifact
(debanjanbasuaus/littlebit2-inkling2mini-v5).

The v5 artifact stores one integer code per BYTE (group 128) instead of
bit-packing the row (group 64); the loader reads the layout from the
artifact's `<bank>.expert_meta` tensor.

Pipeline:
  1. build the HF skeleton from the compressed artifact via the shared
     loader (dense NVFP4 dequant + on-demand intN expert decoders, GPU-side),
  2. generate from a few prompts (quality smoke),
  3. compare decoded experts + dense matrices against the real
     thinkingmachines/Inkling-2-Mini source via HTTP Range (never downloads
     the 19.5 GB source; only the tensors needed),
  4. write eval_report.json.

Reuses kaggle/inkling-lora/v4_artifact.py (inlined by build_kernel.py).
"""

import json
import os
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"


def find_artifact() -> Path:
    """Locate the v5 dataset anywhere under /kaggle/input (Kaggle nests
    dataset contents, e.g. /kaggle/input/<slug>/output/...)."""
    inp = Path("/kaggle/input")
    for d in sorted(inp.rglob("config.json")):
        parent = d.parent
        if (parent / "manifest.json").is_file() or (parent / "model.safetensors.index.json").is_file():
            return parent
    for d in sorted(inp.rglob("config.json")):
        if any((d.parent).glob("hybrid-*.safetensors.zst")):
            return d.parent
    raise SystemExit("v5 artifact dataset not found under /kaggle/input")


ARTIFACT = find_artifact()


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup_stack() -> None:
    """Same pinned-install + vendoring as the LoRA kernel."""
    import subprocess
    log("installing the ML stack (transformers==5.24.1 first)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers==5.24.1", "accelerate", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("pinned transformers install failed; falling back to unpinned:")
        log(r.stderr[-500:])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers", "accelerate", "datasets",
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
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count()}")


def _vendor_inkling2_loop() -> None:
    import urllib.request
    import transformers
    base = ("https://raw.githubusercontent.com/huggingface/transformers/"
            "v5.24.1/src/transformers/models/inkling2_loop/")
    pkg = Path(transformers.__file__).resolve().parent / "models" / "inkling2_loop"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "from .modeling_inkling2_loop import *\nfrom .configuration_inkling2_loop import *\n")
    for fn in ("modeling_inkling2_loop.py", "configuration_inkling2_loop.py"):
        urllib.request.urlretrieve(base + fn, pkg / fn)
    log(f"vendored inkling2_loop into {pkg}")


def _http_range(url: str, start: int, end: int) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def _remote_safetensors_header(url: str) -> tuple[dict, int]:
    n = int.from_bytes(_http_range(url, 0, 7), "little")
    header = json.loads(_http_range(url, 8, 8 + n - 1))
    return header, 8 + n


def _remote_tensor(url: str, header: dict, data_start: int, name: str) -> "torch.Tensor":
    import torch
    meta = header[name]
    start, end = meta["data_offsets"]
    buf = _http_range(url, data_start + start, data_start + end - 1)
    dtype = {
        "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
        "I32": torch.int32, "I64": torch.int64, "U16": torch.uint16,
        "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
        "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
    }[meta["dtype"]]
    return torch.frombuffer(bytearray(buf), dtype=dtype).reshape(meta["shape"]).clone()


# ---- source-checkpoint expert decoders (from inkling_dequant.py) ----------
# The published thinkingmachines/Inkling-2-Mini stores routed experts as
# NVFP4 (layers 0-19) or MXFP8 (layers 20-23).

FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
NVFP4_DENOMINATOR = 2688.0
UE8M0_BIAS = 127


def decode_nvfp4_experts(codes_u8, block_scale, amax,
                         denominator: float = NVFP4_DENOMINATOR):
    import torch
    device = codes_u8.device
    e, rows, half = codes_u8.shape
    table = torch.tensor(FP4_E2M1, device=device, dtype=torch.float32)
    lo = table[(codes_u8 & 0x0F).long()]
    hi = table[(codes_u8 >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, rows, half * 2)
    scales = block_scale.to(torch.float32)
    scales = scales.repeat_interleave(16, dim=-1)[..., : vals.shape[-1]]
    global_scale = (amax.to(torch.float32) / denominator).reshape(e, 1, 1)
    return vals * scales * global_scale


def decode_mxfp8_experts(weights_f8, scale_u8):
    import torch
    vals = weights_f8.to(torch.float32)
    exp = scale_u8.to(torch.int32)
    scales = torch.pow(torch.tensor(2.0, device=vals.device, dtype=torch.float32),
                       (exp - UE8M0_BIAS).to(torch.float32))
    scales = scales.repeat_interleave(32, dim=-1)[..., : vals.shape[-1]]
    return vals * scales


def load_model(artifact: Path):
    """Skeleton + dense NVFP4 install + expert decoders (GPU when available)."""
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    import v4_artifact

    tok = AutoTokenizer.from_pretrained(artifact)
    cfg = AutoConfig.from_pretrained(artifact)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    st = v4_artifact.load_dense_weights(model, artifact, device=None)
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
    v4_artifact.materialize_expert_placeholders(model)
    v4_artifact.finalize_dtypes(model)
    # everything non-meta to dev (text stack + head)
    for n, p in model.named_parameters():
        if not p.is_meta:
            p.data = p.data.to(device=dev)
    for n, b in model.named_buffers():
        if not b.is_meta:
            b.data = b.data.to(device=dev)
    model.eval()
    return model, tok


def generate(model, tok, prompts: list[str], max_new_tokens: int = 48) -> list[str]:
    outs = []
    for p in prompts:
        inputs = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0], skip_special_tokens=True)
        outs.append(text)
        log(f"PROMPT: {p!r}\nOUTPUT: {text!r}\n")
    return outs


def compare_against_source(artifact: Path, sample_experts: int = 2,
                           sample_dense: int = 3) -> dict:
    """Decode artifact experts + dense matrices, compare with the real source."""
    import torch
    import v4_artifact as v4
    from v4_artifact import decode_nvfp4_dense

    url = ("https://huggingface.co/thinkingmachines/Inkling-2-Mini/"
           "resolve/main/model-00001-of-00001.safetensors")
    log("reading the remote safetensors header via HTTP Range")
    header, data_start = _remote_safetensors_header(url)
    keys = set(header) - {"__metadata__"}
    log(f"remote header: {len(keys)} tensors")

    shards = v4.open_artifact(artifact)
    index = json.loads((artifact / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)

    results = {"experts": [], "dense": []}

    # ---- experts: artifact intN decode vs source NVFP4 decode -------------
    banks = sorted({n[:-len(".expert_codecs")] for n in wm if n.endswith(".expert_codecs")})
    log(f"{len(banks)} expert banks in the artifact")
    for bank in banks[:sample_experts]:
        which = "w13" if bank.endswith("w13_weight") else "w2"
        layer = bank.split(".")[3]
        base = f"model.llm.layers.{layer}.mlp.experts"
        sw, ss, sa, sd = (f"{base}.{which}_weight", f"{base}.{which}_weight_scale",
                          f"{base}.{which}_weight_amax",
                          f"{base}.{which}_weight_outer_scale_denominator")
        if not all(k in keys for k in (sw, ss, sa, sd)):
            results["experts"].append({"param": bank, "error": "source tensors not found"})
            continue
        from v4_artifact import decode_intn_expert
        cc = v4.ExpertCodecs(shards[wm[bank + ".expert_codecs"]], bank, 128)
        log(f"fetching {base}.{which}_weight via HTTP Range")
        decoded_src = decode_nvfp4_experts(
            _remote_tensor(url, header, data_start, sw),
            _remote_tensor(url, header, data_start, ss),
            _remote_tensor(url, header, data_start, sa),
            float(_remote_tensor(url, header, data_start, sd).reshape(-1)[0]))
        rows, cols = decoded_src.shape[1], decoded_src.shape[2]
        for eidx in (0, 64, 127):
            src_t = decoded_src[eidx].to(torch.float32)
            # artifact decode: codes/scale/bias via ShardReader (CPU tensors)
            bits = int(cc.codecs[eidx])
            codes = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.codes")
            scale = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.scale")
            bias = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.bias")
            got = decode_intn_expert(codes, scale, bias, bits, rows, cols,
                                      cc.layout, cc.group).to(torch.float32)
            rel = float(torch.linalg.norm(got - src_t) /
                        torch.linalg.norm(src_t).clamp_min(1e-12))
            cos = float(torch.nn.functional.cosine_similarity(
                got.flatten().unsqueeze(0), src_t.flatten().unsqueeze(0)).item())
            results["experts"].append({"param": bank, "expert": eidx,
                                       "rel_fro_err": round(rel, 6),
                                       "cosine": round(cos, 6)})
            log(f"  {bank} e{eidx}: rel={rel:.4f} cos={cos:.5f}")

    # ---- dense: artifact NVFP4 decode vs source bf16 ----------------------
    dense_names = sorted({k[: -len(".weight.weight")] for k in wm
                          if k.endswith(".weight.weight") and "experts" not in k})
    picked = [n for n in dense_names if n.startswith("model.llm.")][:sample_dense]
    for name in picked:
        src_name = None
        # source checkpoint stores the logical name; try the direct mapping
        cand = name.replace("model.llm.", "model.language_model.")
        for k in (name, cand):
            if k in keys:
                src_name = k
                break
        if src_name is None:
            results["dense"].append({"param": name, "error": "source tensor not found"})
            continue
        codes = shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight")
        scale = shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight_scale")
        amax_t = (shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight_amax")
                  if wm.get(name + ".weight.weight_amax") else None)
        denom_t = (shards[wm[name + ".weight.weight"]].tensor(
                       name + ".weight.weight_outer_scale_denominator")
                   if wm.get(name + ".weight.weight_outer_scale_denominator") else None)
        rows, cols = scale.shape[0], codes.shape[1] * 2
        got = decode_nvfp4_dense(codes, scale, amax_t, denom_t, rows, cols)
        src_t = _remote_tensor(url, header, data_start, src_name).to(torch.float32)
        if tuple(src_t.shape) != tuple(got.shape):
            results["dense"].append({"param": name, "error":
                                     f"shape {tuple(got.shape)} vs {tuple(src_t.shape)}"})
            continue
        rel = float(torch.linalg.norm(got - src_t) /
                    torch.linalg.norm(src_t).clamp_min(1e-12))
        cos = float(torch.nn.functional.cosine_similarity(
            got.flatten().unsqueeze(0), src_t.flatten().unsqueeze(0)).item())
        results["dense"].append({"param": name, "rel_fro_err": round(rel, 6),
                                 "cosine": round(cos, 6)})
        log(f"  dense {name}: rel={rel:.4f} cos={cos:.5f}")

    return results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    log(f"v4 artifact at {ARTIFACT}")

    model, tok = load_model(ARTIFACT)

    prompts = [
        "The capital of France is",
        "In 1969, humans first landed on the",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    ]
    samples = generate(model, tok, prompts)
    (OUT / "samples.txt").write_text("\n\n".join(samples))

    quality = compare_against_source(ARTIFACT)

    report = {
        "artifact": str(ARTIFACT),
        "samples": samples,
        "quality_vs_source": quality,
        "torch": torch.__version__,
    }
    (OUT / "eval_report.json").write_text(json.dumps(report, indent=2))
    log("report written")
    print("\nEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
