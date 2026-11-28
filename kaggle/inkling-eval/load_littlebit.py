"""Load a LittleBit-2 Inkling-2-Mini artifact into a model for inference.

Two entry points:

  load_littlebit_model(artifact_dir, ...)
      Builds the model from the artifact's config.json and installs the
      LittleBit factors into every quantized module.

  install_factors(model, artifact_dir, ...)
      Installs the factors into an already-constructed model.

The LittleBit forward is the upstream one:

    y = (((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T * u1

which equals W_hat = (U * (u1 u2)) @ (V * (v1 v2)).T with Uq/Vq the +-1 signs.

For the stacked routed-expert parameters the artifact stores one factor group
per expert (stacked as [E, ...]).  They are written back into the original
nn.Parameter as a reconstructed dense matrix, because the upstream
Inkling2Loop expert kernel indexes a stacked tensor.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from littlebit_core import (  # noqa: E402
    PIECE_SUFFIXES, decode_group, group_pieces, littlebit_forward,
    reconstruct_group, split_group_key,
)


def load_artifact_tensors(artifact_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load every factor tensor from the artifact into one dict (memory heavy)."""
    artifact_dir = Path(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    out: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in index["weight_map"].items():
        by_shard[shard].append(name)
    for shard, names in by_shard.items():
        with safe_open(str(artifact_dir / shard), framework="pt", device="cpu") as f:
            for name in names:
                out[name] = f.get_tensor(name)
    return out


def open_artifact_shards(artifact_dir: str | Path):
    """Open every artifact shard for random access (lazy, low memory)."""
    artifact_dir = Path(artifact_dir)
    index = json.loads((artifact_dir / "model.safetensors.index.json").read_text())
    handles = {}
    for shard in sorted(set(index["weight_map"].values())):
        handles[shard] = safe_open(str(artifact_dir / shard), framework="pt", device="cpu")
    return index, handles


def fetch_tensor(index: dict, handles: dict, name: str) -> torch.Tensor:
    """Fetch one tensor from the lazily-opened artifact shards."""
    shard = index["weight_map"][name]
    return handles[shard].get_tensor(name)


class LittleBitLinearModule(torch.nn.Module):
    """A drop-in LittleBitLinear holding the factors and running the
    LittleBit forward. The factors are buffers, so they follow the module to
    the model device without becoming trainable parameters."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("Uq", torch.zeros(out_features, 1), persistent=False)
        self.register_buffer("Vq", torch.zeros(1, in_features), persistent=False)
        self.register_buffer("u1", torch.zeros(1, out_features), persistent=False)
        self.register_buffer("u2", torch.zeros(1, 1), persistent=False)
        self.register_buffer("v1", torch.zeros(1, 1), persistent=False)
        self.register_buffer("v2", torch.zeros(1, in_features), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v2 = self.v2.to(x.dtype)
        v1 = self.v1.to(x.dtype)
        u2 = self.u2.to(x.dtype)
        u1 = self.u1.to(x.dtype)
        y = (x * v2) @ self.Vq.to(x.dtype).t()
        y = y * (v1 * u2)
        y = y @ self.Uq.to(x.dtype).t()
        return y * u1


def _set_module(model: torch.nn.Module, path: str, new: torch.nn.Module) -> bool:
    parent_path, _, attr = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    if not hasattr(parent, attr):
        return False
    setattr(parent, attr, new)
    return True


def interleave_dim1(tensor: torch.Tensor) -> torch.Tensor:
    """Reproduce transformers' Interleave(dim=1) conversion op.

    transformers/core_model_loading.py::Interleave.convert (forward mode)
    does, for dim=1:

        shape[1:2] = [shape[1] // 2, 2]
        tensor = tensor.reshape(shape).transpose(1, 2).reshape(orig_shape)

    Applied to the w13 expert stack [E, 2*inter, hidden] this converts the
    checkpoint's interleaved layout into the [E, 2*inter, hidden] layout that
    Inkling2LoopExperts.gate_up_proj expects (gate/up halves).
    """
    orig = tensor.shape
    shape = list(orig)
    shape[1:2] = [shape[1] // 2, 2]
    return tensor.reshape(shape).transpose(1, 2).reshape(orig).contiguous()


# Source-checkpoint parameter name -> transformers model parameter name.
# Mirrors transformers/conversion_mapping.py :: mapping["inkling2_text"], so
# artifact factor groups can be matched to the model's actual modules.
NAME_MAP: list[tuple[str, str]] = [
    (r"model\.llm\.unembed\.", "lm_head."),
    (r"model\.llm\.", "model.language_model."),
    (r"embed\.weight", "embed_tokens.weight"),
    (r"embed_norm\.", "embed_tokens.embed_norm."),
    (r"mlp\.experts\.w13_weight", "mlp.experts.gate_up_proj"),
    (r"mlp\.experts\.w2_weight", "mlp.experts.down_proj"),
    (r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias"),
    (r"\.attn\.", ".self_attn."),
    (r"self_attn\.wq_du", "self_attn.q_proj.linear"),
    (r"self_attn\.wk_dv", "self_attn.k_proj.linear"),
    (r"self_attn\.wv_dv", "self_attn.v_proj.linear"),
    (r"self_attn\.wo_ud", "self_attn.o_proj.linear"),
    (r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj"),
    (r"mlp_norm", "post_attention_layernorm"),
    (r"attn_norm", "input_layernorm"),
    (r"(q|k|v)_input_norm", r"\1_input_layernorm"),
]


def to_model_name(src_name: str) -> str:
    """Map a source-checkpoint tensor name to the transformers model name."""
    import re as _re
    n = src_name
    for pat, rep in NAME_MAP:
        n = _re.sub(pat, rep, n)
    return n


def raw_name_for(model_name: str) -> str:
    """Inverse of to_model_name: source-checkpoint name for a model name."""
    n = model_name
    if n.startswith("lm_head."):
        n = "model.llm.unembed." + n[len("lm_head."):]
    elif n.startswith("model.language_model."):
        n = "model.llm." + n[len("model.language_model."):]
        # reverse the one-to-one renames (language-model scope only; the
        # vision tower keeps its own self_attn names in both conventions)
        n = n.replace("mlp.experts.gate_up_proj", "mlp.experts.w13_weight")
        n = n.replace("mlp.experts.down_proj", "mlp.experts.w2_weight")
        n = n.replace(".self_attn.q_proj.linear", ".attn.wq_du")
        n = n.replace(".self_attn.k_proj.linear", ".attn.wk_dv")
        n = n.replace(".self_attn.v_proj.linear", ".attn.wv_dv")
        n = n.replace(".self_attn.o_proj.linear", ".attn.wo_ud")
        n = n.replace(".self_attn.o_proj.gate_proj", ".attn.gate_attn")
        n = n.replace(".self_attn.", ".attn.")
        n = n.replace("embed_tokens.embed_norm.", "embed_norm.")
        n = n.replace("embed_tokens.weight", "embed.weight")
        n = n.replace("mlp.gate.e_score_correction_bias", "mlp.gate.bias")
    return n


class LittleBitExpertsModule(torch.nn.Module):
    """Replaces ``Inkling2LoopExperts``: holds the LittleBit factors for every
    routed expert and reproduces the upstream forward exactly, in O(split).

    Upstream (transformers Inkling2LoopExperts.forward):

        for expert_idx in expert_hit:
            gate_up = F.linear(current_state, gate_up_proj[expert_idx])
            gate, up = gate_up.chunk(2, dim=-1)
            h = act_fn(gate, up)
            out = F.linear(h, down_proj[expert_idx])
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, out)

    where ``gate_up_proj`` is the dequantized w13 with Interleave(dim=1)
    applied and ``down_proj`` is the dequantized w2.  Both matrices are held
    here only as their LittleBit factors (Uq/Vq sign matrices + u1/u2/v1/v2
    scale vectors), ~8 MB per layer instead of ~1.5 GB of dense weights.

    The w13 factors reconstruct the checkpoint's interleaved rows, so the
    Interleave(dim=1) that transformers applies on load is folded into
    ``_gate_up_out`` below.
    """

    def __init__(self, original=None):
        super().__init__()
        self.num_experts = getattr(original, "num_experts", None)
        self.act_fn = getattr(original, "act_fn", None)
        # Registered as buffers so model.to(device) moves them together with
        # the rest of the model.  (U/V packed sign matrices are int32; the
        # scale vectors are bf16.)
        for name in ["gate_up_factors", "gate_up_v_factors", "gate_up_u1",
                     "gate_up_u2", "gate_up_v1", "gate_up_v2",
                     "down_factors", "down_v_factors", "down_u1",
                     "down_u2", "down_v1", "down_v2"]:
            self.register_buffer(name, None, persistent=False)
        self.gate_up_u_shape: tuple[int, int] | None = None
        self.gate_up_v_shape: tuple[int, int] | None = None
        self.down_u_shape: tuple[int, int] | None = None
        self.down_v_shape: tuple[int, int] | None = None

    def set_factors(self, which: str, group: dict[str, torch.Tensor]) -> None:
        """Install one stacked factor group (gate_up or down)."""
        for suf, attr in (("U_packed", "factors"), ("V_packed", "v_factors"),
                          ("u1", "u1"), ("u2", "u2"),
                          ("v1", "v1"), ("v2", "v2")):
            setattr(self, f"{which}_{attr}", group[suf])
        setattr(self, f"{which}_u_shape", tuple(group["U_shape"].tolist()))
        setattr(self, f"{which}_v_shape", tuple(group["V_shape"].tolist()))

    def _deinterleave_rows(self, y: torch.Tensor) -> torch.Tensor:
        """Undo Interleave(dim=1) on a [tokens, 2*inter] activation.

        transformers applies Interleave(dim=1) to the w13 WEIGHT; the
        equivalent on the output of W^T x is the inverse permutation on the
        output columns, which for this op is the same reshape/transpose pair.
        """
        shape = list(y.shape)
        shape[-1:] = [shape[-1] // 2, 2]
        return y.reshape(shape).transpose(-1, -2).reshape(y.shape).contiguous()

    def gate_up_group(self, e: int) -> dict:
        return {
            "U_packed": self.gate_up_factors[e], "V_packed": self.gate_up_v_factors[e],
            "u1": self.gate_up_u1[e], "u2": self.gate_up_u2[e],
            "v1": self.gate_up_v1[e], "v2": self.gate_up_v2[e],
        }

    def down_group(self, e: int) -> dict:
        return {
            "U_packed": self.down_factors[e], "V_packed": self.down_v_factors[e],
            "u1": self.down_u1[e], "u2": self.down_u2[e],
            "v1": self.down_v1[e], "v2": self.down_v2[e],
        }

    def _littlebit_linear(self, x, group, u_shape, v_shape):
        """LittleBit forward: y = (((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T * u1."""
        from littlebit_core import binary_unpack
        uq = binary_unpack(group["U_packed"], u_shape).to(x.dtype)
        vq = binary_unpack(group["V_packed"], v_shape).to(x.dtype)
        y = (x * group["v2"].to(x.dtype)) @ vq.t()
        y = y * (group["v1"].to(x.dtype) * group["u2"].to(x.dtype))
        y = y @ uq.t()
        return y * group["u1"].to(x.dtype)

    def forward(self, hidden_states: torch.Tensor,
                top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        import torch.nn.functional as F
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(
                top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(
                expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gu = self._littlebit_linear(
                current_state, self.gate_up_group(expert_idx),
                self.gate_up_u_shape, self.gate_up_v_shape)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate, up)
            out = self._littlebit_linear(
                h, self.down_group(expert_idx),
                self.down_u_shape, self.down_v_shape)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states.to(hidden_states.dtype)


def install_factors(model: torch.nn.Module, artifact_dir: str | Path,
                    device: str | torch.device = "cpu",
                    verbose: bool = True) -> dict[str, int]:
    """Install LittleBit factors into ``model`` in place."""
    artifact_dir = Path(artifact_dir)
    # Stream factor groups lazily from the safetensors shards instead of
    # holding all 4972 tensors in RAM at once.
    index, handles = open_artifact_shards(artifact_dir)
    # Map every artifact factor-group key to the transformers model's
    # parameter name (NAME_MAP mirrors transformers' conversion mapping).
    group_keys = sorted({to_model_name(k[: -len(s)]) for k in index["weight_map"]
                         for s in PIECE_SUFFIXES if k.endswith(s)})

    # raw (artifact) name for every model-named group key
    raw_for = {}
    for k in index["weight_map"]:
        for s in PIECE_SUFFIXES:
            if k.endswith(s):
                raw_for[to_model_name(k[: -len(s)])] = k[: -len(s)]
                break

    def load_group(key: str) -> dict[str, torch.Tensor]:
        raw = raw_for.get(key, key)
        g = {}
        for s in PIECE_SUFFIXES:
            n = raw + s
            if n in index["weight_map"]:
                g[s[1:]] = fetch_tensor(index, handles, n)
        return g

    groups: dict[str, dict[str, torch.Tensor]] = {}

    stats = {"modules_patched": 0, "experts_installed": 0, "experts_rebuilt": 0,
             "tensors_skipped": 0}

    def assign(param: torch.nn.Parameter, value: torch.Tensor) -> None:
        """Write ``value`` into ``param`` in place.

        If the model was built on the meta device the parameter holds no data,
        so it is materialized first, directly on ``device``.  This keeps peak
        CPU RAM at one reconstructed matrix instead of a second full model.
        """
        if param.is_meta:
            # Materialize on CPU in the dtype the model declared for this
            # parameter (e.g. the MoE router weight is fp32 by design).
            # value.dtype is the reconstruction dtype (bf16), so it cannot be
            # used here without breaking mixed-dtype modules.
            new = torch.empty(param.shape, dtype=torch.float32, device="cpu")
            module_path, _, attr = param_name.rpartition(".")
            parent = model.get_submodule(module_path) if module_path else model
            setattr(parent, attr, torch.nn.Parameter(new, requires_grad=False))
            new.copy_(value.to(new.dtype))
            return
        param.data.copy_(value.to(param.dtype))

    # 1) 2-D weights: install the reconstructed matrix into each matching
    #    parameter.  Iterate named_parameters (not named_modules) because
    #    the artifact keys end in ".weight" while module paths do not.
    for path, param in list(model.named_parameters()):
        if param.ndim != 2:
            continue
        param_name = path
        if path in group_keys:
            w = reconstruct_group(load_group(path))
        else:
            prefix = path + ".chunk"
            matches = sorted(k for k in group_keys if k.startswith(prefix + "."))
            if not matches:
                stats["tensors_skipped"] += 1
                if param.is_meta:
                    # The artifact does not cover this tensor (e.g. a bias or
                    # norm the LittleBit run left verbatim elsewhere); keep a
                    # zero tensor so nothing in the model stays on the meta
                    # device.
                    param_name = path
                    assign(param, torch.zeros(param.shape, dtype=torch.bfloat16))
                continue
            w = torch.cat([reconstruct_group(load_group(k)) for k in matches], dim=0)
        if tuple(w.shape) == tuple(param.shape):
            assign(param, w)
            stats["modules_patched"] += 1
        else:
            stats["tensors_skipped"] += 1
            if verbose:
                print(f"  shape mismatch for {path}: "
                      f"{tuple(w.shape)} vs {tuple(param.shape)}")
            del w

    # 2) 3-D stacked expert parameters: install the FACTORS, not the dense
    # stack.  The 48 expert tensors reconstruct to ~49 GB in bf16 (26.39B
    # parameter MoE), which cannot fit a Kaggle session's ~30 GB of host RAM.
    # Their LittleBit factors are only ~193 MB total, and the LittleBit
    # forward y = (((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T * u1 runs in O(split)
    # instead of O(n*m).  So the whole Inkling2LoopExperts module is replaced
    # with a LittleBitExpertsModule that holds Uq/Vq/u1/u2/v1/v2 as buffers
    # and reproduces the upstream forward exactly.
    #
    # The w13 factors reconstruct the checkpoint's interleaved rows; the
    # Interleave(dim=1) that transformers applies on load is folded into the
    # module's forward instead (see LittleBitExpertsModule.forward).
    expert_group_keys = {
        k for k in group_keys
        if k.endswith(".gate_up_proj") or k.endswith(".down_proj")
    }
    # Both expert matrices live in the SAME Inkling2LoopExperts module
    # (...mlp.experts.{gate_up_proj, down_proj}), so group by module path.
    by_module: dict[str, dict[str, dict]] = {}
    for name in expert_group_keys:
        module_path = name.rpartition(".")[0]
        by_module.setdefault(module_path, {})[name] = load_group(raw_for[name])

    for module_path, groups in by_module.items():
        try:
            original = model.get_submodule(module_path)
        except AttributeError:
            stats["tensors_skipped"] += 1
            continue
        lb = LittleBitExpertsModule(original)
        gu = groups.get(module_path + ".gate_up_proj")
        dn = groups.get(module_path + ".down_proj")
        if gu is not None:
            lb.set_factors("gate_up", gu)
        if dn is not None:
            lb.set_factors("down", dn)
        if _set_module(model, module_path, lb):
            stats["experts_installed"] += 1
            if verbose:
                print(f"  installed factor experts for {module_path}")
        else:
            stats["tensors_skipped"] += 1

    # 3) anything still on the meta device gets a zero tensor, so nothing
    #    breaks when the model is moved to its final device.  Buffers (e.g.
    #    the router's e_score_correction_bias) are not parameters, so they
    #    need their own pass.
    for name, buf in list(model.named_buffers()):
        if buf.is_meta:
            module_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(module_path) if module_path else model
            new = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")
            parent._buffers[attr] = new
    for name, param in list(model.named_parameters()):
        if param.is_meta:
            param_name = name
            assign(param, torch.zeros(param.shape, dtype=torch.bfloat16))

    if verbose:
        print(f"install_factors: {stats}")
    return stats


def load_littlebit_model(artifact_dir: str | Path, device: str = "cpu",
                          dtype: torch.dtype = torch.bfloat16):
    """Build the model from the artifact and install the LittleBit factors."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    artifact_dir = Path(artifact_dir)
    config = AutoConfig.from_pretrained(str(artifact_dir))
    model = AutoModelForImageTextToText.from_config(config, dtype=dtype)
    install_factors(model, artifact_dir, device=device)
    return model.to(device=device, dtype=dtype)
