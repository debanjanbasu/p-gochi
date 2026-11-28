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
    decode_group, group_pieces, littlebit_forward, reconstruct_group,
    split_group_key,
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


def install_factors(model: torch.nn.Module, artifact_dir: str | Path,
                    device: str | torch.device = "cpu",
                    verbose: bool = True) -> dict[str, int]:
    """Install LittleBit factors into ``model`` in place."""
    artifact_dir = Path(artifact_dir)
    tensors = load_artifact_tensors(artifact_dir)
    groups = group_pieces(tensors)

    stats = {"modules_patched": 0, "experts_rebuilt": 0, "tensors_skipped": 0}

    # 1) 2-D modules: replace the nn.Linear with a LittleBitLinearModule.
    for path, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        group = groups.get(path)
        if group is None:
            prefix = path + ".chunk"
            matches = sorted(k for k in groups if k.startswith(prefix + "."))
            if matches:
                rows = [reconstruct_group(groups[k]) for k in matches]
                weight = torch.cat(rows, dim=0)
                if weight.shape == (module.out_features, module.in_features):
                    module.weight.data.copy_(weight.to(module.weight.dtype))
                    stats["modules_patched"] += 1
                else:
                    stats["tensors_skipped"] += 1
                continue
            stats["tensors_skipped"] += 1
            continue
        uq, vq, scales = decode_group(group)
        lb = LittleBitLinearModule(module.in_features, module.out_features)
        lb.Uq = uq.to(device)
        lb.Vq = vq.to(device)
        lb.u1 = scales["u1"].unsqueeze(0).to(device)
        lb.u2 = scales["u2"].unsqueeze(0).to(device)
        lb.v1 = scales["v1"].unsqueeze(0).to(device)
        lb.v2 = scales["v2"].unsqueeze(0).to(device)
        if _set_module(model, path, lb):
            stats["modules_patched"] += 1
        else:
            stats["tensors_skipped"] += 1

    # 2) 3-D stacked expert parameters: rebuild the dense stack.
    #
    # The artifact's expert factor groups use the SOURCE checkpoint names
    # (model.llm.layers.N.mlp.experts.w13_weight / .w2_weight), while the
    # transformers model names the parameters
    #     model.llm.layers.N.mlp.experts.gate_up_proj   (from w13)
    #     model.llm.layers.N.mlp.experts.down_proj      (from w2)
    # and transformers additionally applies Interleave(dim=1) to the w13
    # result (see transformers/conversion_mapping.py :: inkling2_loop_experts
    # and core_model_loading.py :: Inkling2LoopDequantizeExperts).  We
    # reproduce that exactly so the installed weights match what
    # AutoModelForCausalLM.from_pretrained would have produced.
    expert_groups = {
        key: group for key, group in groups.items()
        if key.endswith(".w13_weight") or key.endswith(".w2_weight")
    }
    for name, param in list(model.named_parameters()):
        if param.ndim != 3:
            continue
        src = None
        interleave = False
        if name.endswith(".gate_up_proj"):
            cand = name[: -len(".gate_up_proj")] + ".w13_weight"
            if cand in expert_groups:
                src, interleave = cand, True
        elif name.endswith(".down_proj"):
            cand = name[: -len(".down_proj")] + ".w2_weight"
            if cand in expert_groups:
                src = cand
        if src is None:
            # fall back to an exact-name match (e.g. a model that keeps the
            # original expert parameter names)
            if name in groups:
                src = name
            else:
                continue
        group = groups[src]
        n_exp = param.shape[0]
        stack = torch.stack([reconstruct_group(group, expert_idx=e) for e in range(n_exp)], dim=0)
        if interleave:
            stack = interleave_dim1(stack)
        if tuple(stack.shape) == tuple(param.shape):
            param.data.copy_(stack.to(param.dtype))
            stats["experts_rebuilt"] += 1
        else:
            stats["tensors_skipped"] += 1
            if verbose:
                print(f"  expert shape mismatch for {name}: "
                      f"{tuple(stack.shape)} vs {tuple(param.shape)}")

    if verbose:
        print(f"install_factors: {stats}")
    return stats


def load_littlebit_model(artifact_dir: str | Path, device: str = "cpu",
                          dtype: torch.dtype = torch.bfloat16):
    """Build the model from the artifact and install the LittleBit factors."""
    from transformers import AutoConfig, AutoModelForCausalLM

    artifact_dir = Path(artifact_dir)
    config = AutoConfig.from_pretrained(str(artifact_dir))
    model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    install_factors(model, artifact_dir, device=device)
    return model.to(device=device, dtype=dtype)
