#!/usr/bin/env python3
"""Build a deterministic, text-only Inkling2Loop CPU golden fixture.

Run from the repository root with:
    .venv/bin/python kaggle/inkling-golden/make_golden.py

No reference source files are modified and no forward hooks are needed: this
Transformers version exposes per-layer-visit states via output_hidden_states.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig


SEED = 20261128
TOKEN_IDS = [3, 11, 7, 42, 19]


def tiny_config() -> Inkling2LoopTextConfig:
    """Small but representative: pre/loop/post layers and both attention types."""
    return Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=60,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=16,
        # Scale the real every-sixth-layer full-attention cadence with block size.
        layer_types=["hybrid_sliding", "hybrid"] * 3,
        d_rel=4,
        rel_extent=16,
        log_scaling_n_floor=64,
        max_position_embeddings=128,
        moe_intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
        attention_dropout=0.0,
        eos_token_id=59,
        use_cache=True,
    )


def execution_layout(config: Inkling2LoopTextConfig) -> list[tuple[int, int]]:
    """Return (physical layer, zero-based loop pass) in execution order."""
    start = config.loop_layer_index_start
    end = config.loop_layer_index_end
    layout = [(layer, 0) for layer in range(start)]
    for pass_idx in range(config.loop_num_passes):
        layout.extend((layer, pass_idx) for layer in range(start, end))
    layout.extend((layer, 0) for layer in range(end, config.num_hidden_layers))
    assert len(layout) == config.total_num_hidden_layers
    return layout


def cache_layout(config: Inkling2LoopTextConfig) -> list[tuple[int, int]]:
    """DynamicCache stores physical slots first, then appended loop passes."""
    layout = [
        (layer, 0) for layer in range(config.num_hidden_layers)
    ]
    for pass_idx in range(1, config.loop_num_passes):
        layout.extend(
            (layer, pass_idx)
            for layer in range(config.loop_layer_index_start, config.loop_layer_index_end)
        )
    assert len(layout) == config.total_num_hidden_layers
    return layout


def cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    # Clone aliases too: the recorder's final visit and final state share storage.
    return tensor.detach().to(device="cpu").contiguous().clone()


def activation_tensors(
    prefix: str,
    input_ids: torch.Tensor,
    outputs,
    config: Inkling2LoopTextConfig,
) -> dict[str, torch.Tensor]:
    hidden_states = outputs.hidden_states
    assert hidden_states is not None
    layout = execution_layout(config)
    assert len(hidden_states) == len(layout) + 1, (
        f"Expected embedding + {len(layout)} visits, got {len(hidden_states)} states"
    )

    tensors = {
        f"{prefix}input_ids": cpu_tensor(input_ids),
        f"{prefix}logits": cpu_tensor(outputs.logits),
        f"{prefix}embedding_hidden_state": cpu_tensor(hidden_states[0]),
        f"{prefix}final_hidden_state": cpu_tensor(hidden_states[-1]),
        f"{prefix}layer_visit_hidden_states": cpu_tensor(torch.stack(hidden_states[1:])),
        f"{prefix}visit_physical_layer": torch.tensor(
            [layer for layer, _ in layout], dtype=torch.int64
        ),
        f"{prefix}visit_loop_pass": torch.tensor(
            [pass_idx for _, pass_idx in layout], dtype=torch.int64
        ),
    }
    for visit, ((layer, pass_idx), hidden) in enumerate(zip(layout, hidden_states[1:])):
        name = f"{prefix}visit_{visit:02d}__layer_{layer:02d}__pass_{pass_idx}"
        tensors[name] = cpu_tensor(hidden)
    return tensors


def snapshot_cache(cache, prefix: str, config: Inkling2LoopTextConfig) -> dict[str, torch.Tensor]:
    """Snapshot every per-slot KV and all four convolution states."""
    assert len(cache.layers) == config.total_num_hidden_layers
    tensors: dict[str, torch.Tensor] = {}
    for slot, ((physical, pass_idx), layer) in enumerate(zip(cache_layout(config), cache.layers)):
        base = f"{prefix}slot_{slot:02d}__layer_{physical:02d}__pass_{pass_idx}"
        for name in ("keys", "values"):
            value = getattr(layer, name)
            assert value is not None, f"Missing {base}.{name}"
            tensors[f"{base}.{name}"] = cpu_tensor(value)
        for state_idx in range(config.number_of_conv_states):
            value = layer.conv_states[state_idx]
            assert value is not None, f"Missing {base}.conv_{state_idx}"
            tensors[f"{base}.conv_{state_idx}"] = cpu_tensor(value)
    return tensors


def save_tensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    assert len(tensors) == len(set(tensors)), "Duplicate safetensors keys"
    for key, tensor in tensors.items():
        assert tensor.device.type == "cpu", f"{key} is not on CPU"
        assert not tensor.is_floating_point() or torch.isfinite(tensor).all(), f"{key} is non-finite"
    # safetensors does not canonicalize multi-entry metadata ordering. One JSON
    # value keeps the complete file byte-for-byte deterministic across processes.
    canonical_metadata = {
        "fixture_json": json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    }
    save_file(tensors, str(path), metadata=canonical_metadata)


def print_shapes(title: str, tensors: dict[str, torch.Tensor]) -> None:
    print(f"\n{title} ({len(tensors)} tensors):")
    for key, tensor in tensors.items():
        print(f"  {key}: shape={list(tensor.shape)}, dtype={tensor.dtype}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/inkling_golden"))
    args = parser.parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    config = tiny_config()
    model = Inkling2LoopForCausalLM(config)
    model = model.to(device="cpu", dtype=torch.float32).eval()
    assert model.config is config
    assert not any(p.is_cuda for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters())

    state_dict = {key: cpu_tensor(value) for key, value in model.state_dict().items()}
    tensor_map = {
        key: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for key, value in state_dict.items()
    }
    save_tensors(
        output_dir / "model.safetensors",
        state_dict,
        {"format": "pt", "fixture": "inkling2loop-text-only-f32-seed-20261128"},
    )
    config.to_json_file(output_dir / "config.json")
    (output_dir / "tensor_map.json").write_text(
        json.dumps(tensor_map, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    input_ids = torch.tensor([TOKEN_IDS], dtype=torch.long, device="cpu")
    with torch.inference_mode():
        full = model(
            input_ids=input_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    reference = activation_tensors("", input_ids, full, config)
    save_tensors(
        output_dir / "reference.safetensors",
        reference,
        {
            "format": "pt",
            "hidden_states_semantics": (
                "embedding, then decoder visits in execution order; Transformers ties the last visit entry "
                "to the final normalized hidden state"
            ),
            "loop_pass": "zero-based; pass 0 on non-loop layers means the sole visit",
        },
    )

    # Use one mutable DynamicCache for a four-token prefill followed by token 5.
    with torch.inference_mode():
        prefill = model(
            input_ids=input_ids[:, :4],
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        cache = prefill.cache
        assert cache is not None
        prefill_cache = snapshot_cache(cache, "prefill_cache__", config)
        decode = model(
            input_ids=input_ids[:, 4:],
            cache=cache,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        decode_cache = snapshot_cache(cache, "decode_cache__", config)

    decode_reference = activation_tensors("decode__", input_ids[:, 4:], decode, config)
    decode_reference.update(
        {
            "prefill__input_ids": cpu_tensor(input_ids[:, :4]),
            "prefill__logits": cpu_tensor(prefill.logits),
            "full_five_token__input_ids": cpu_tensor(input_ids),
        }
    )
    decode_reference.update(prefill_cache)
    decode_reference.update(decode_cache)
    save_tensors(
        output_dir / "reference_decode.safetensors",
        decode_reference,
        {
            "format": "pt",
            "cache_layout": (
                "physical layers 0..5 first, then physical loop layers 2..3 for pass 1; "
                "keys/values plus conv_0..conv_3 are saved after prefill and after decode"
            ),
            "decode_semantics": "prefill tokens 0..3, then decode token 4 using the same DynamicCache",
        },
    )

    max_abs_logit = full.logits.abs().max().item()
    incremental_delta = (decode.logits[0, -1] - full.logits[0, -1]).abs().max().item()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config_summary = {
        "model_type": config.model_type,
        "dtype": str(next(model.parameters()).dtype),
        "device": "cpu",
        "vocab_size": config.vocab_size,
        "unpadded_vocab_size": config.unpadded_vocab_size,
        "hidden_size": config.hidden_size,
        "physical_layers": config.num_hidden_layers,
        "layer_visits": config.total_num_hidden_layers,
        "layer_types": config.layer_types,
        "loop": [config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes],
        "attention": [config.num_attention_heads, config.num_key_value_heads, config.head_dim],
        "moe": [config.n_routed_experts, config.num_experts_per_tok, config.moe_intermediate_size],
        "vision": False,
        "mtp": False,
    }

    print(f"Wrote golden fixture to {output_dir}")
    print(f"Seed: {SEED}; input ids: {TOKEN_IDS}")
    print(
        f"Model: {len(state_dict)} state_dict tensors, {parameter_count:,} parameters, "
        f"{sum(t.numel() * t.element_size() for t in state_dict.values()):,} state_dict bytes"
    )
    print("Config summary: " + json.dumps(config_summary, sort_keys=True))
    print(f"Full forward max-|logit|: {max_abs_logit:.9f}")
    print(f"Incremental-vs-full final-token max-|delta logit|: {incremental_delta:.9f}")
    print_shapes("reference.safetensors", reference)
    print_shapes("reference_decode.safetensors", decode_reference)
    print(
        f"Cache tensors: {len(prefill_cache)} after prefill and {len(decode_cache)} after decode "
        f"({config.total_num_hidden_layers} slots x keys/values/4 conv states each)."
    )
    print(
        "Reference internals touched: none; no custom hooks, monkey patches, or source edits "
        "(built-in output capture only)."
    )


if __name__ == "__main__":
    main()
