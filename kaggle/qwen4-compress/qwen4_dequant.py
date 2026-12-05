"""Qwen4-35B-A3B source-checkpoint decoders.

The BF16 source checkpoint stores the routed experts as plain BF16 banks:
- ``model.language_model.layers.N.mlp.experts.gate_up_proj``  BF16 [256, 1024, 2048]
- ``model.language_model.layers.N.mlp.experts.down_proj``     BF16 [256, 2048, 512]

(and the same shapes under ``mtp.layers.0.mlp.experts.*``).  There is no
source quantization to invert, so the only job of this module is naming and
the shared-expert classification:

- routed-expert banks end with ``.mlp.experts.gate_up_proj`` /
  ``.mlp.experts.down_proj`` (3-D, leading expert dim 256) → ``"expert"``
- the shared expert is three plain 2-D matrices (``gate_proj``, ``up_proj``,
  ``down_proj`` under ``.mlp.shared_expert.``) → ordinary ``matrix2d``
- the router (``.mlp.gate.weight``) → ordinary ``matrix2d``
- the PLE n-gram embedding shards
  (``.ple.ple_embedding.ngram_embedding.shard_*.weight`` [1250028, 128]) are
  a separate family: ``"ple"``, quantized row-wise so a lookup stays exact.
"""

from __future__ import annotations

import re

import torch

# The PLE embedding row/col dims in this checkpoint.
PLE_ROWS = 1_250_028
PLE_COLS = 128


def expert_tensor_kind(name: str, dtype: str) -> str | None:
    """Classify a Qwen4 expert-family tensor.

    Returns ``"expert"`` for the 3-D routed-expert banks, ``"ple"`` for the
    n-gram embedding shards, or None for everything else.
    """
    if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
        return "expert"
    if ".ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight"):
        return "ple"
    return None


def expert_base_name(name: str) -> str:
    """The `<base>.experts` prefix for a routed-expert bank name."""
    return name  # the bank name IS the base; suffixes carry .codes/.scale/...


def decode_expert_bank(t):
    """Decode a routed-expert bank to float32 [E, out, in].

    The source is BF16, so decoding is a dtype cast.  Splitting the fused
    ``gate_up_proj [E, 1024, 2048]`` into gate/up halves happens in the
    engine, not here: the codec sees one [E, rows, cols] bank either way.
    """
    return t.to(torch.float32)
