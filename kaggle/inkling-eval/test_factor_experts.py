#!/usr/bin/env python3
"""Validate LittleBitExpertsModule's factor forward against dense reconstruction.

The module must reproduce, for every expert e and input x:

    F.linear(x, W_hat_gate_up[e])   with W_hat = LittleBit(w13[e]) interleaved
    F.linear(h, W_hat_down[e])      with W_hat = LittleBit(w2[e])

using only the factors (O(split) work), never the dense [E, out, in] stack.

Run: python kaggle/inkling-eval/test_factor_experts.py   (needs torch)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    torch.manual_seed(0)
    core = load_mod("littlebit_core", HERE / "littlebit_core.py")
    loader = load_mod("load_littlebit", HERE / "load_littlebit.py")

    # synthetic factor group: 8 experts, out=64, in=48, split=16
    # Real model layout: hidden=H, inter=I.
    #   gate_up (w13): out=2I, in=H      -> output dim 2I, chunk -> gate/up of I
    #   down    (w2): out=H,  in=I       -> output dim H (back to residual stream)
    H, I, split = 48, 24, 8
    hidden = H            # residual stream width
    n_exp = 8

    def mk_group(out_f, in_f, s):
        U = torch.randint(0, 2, (n_exp, out_f, s), dtype=torch.int8) * 2 - 1
        V = torch.randint(0, 2, (n_exp, s, in_f), dtype=torch.int8) * 2 - 1
        return {
            "U_packed": torch.stack([core.binary_pack(U[e]) for e in range(n_exp)]),
            "V_packed": torch.stack([core.binary_pack(V[e]) for e in range(n_exp)]),
            "U_shape": torch.tensor([out_f, s]),
            "V_shape": torch.tensor([s, in_f]),
            "u1": torch.randn(n_exp, out_f, dtype=torch.bfloat16),
            "u2": torch.randn(n_exp, s, dtype=torch.bfloat16),
            "v1": torch.randn(n_exp, s, dtype=torch.bfloat16),
            "v2": torch.randn(n_exp, in_f, dtype=torch.bfloat16),
        }

    group = mk_group(2 * I, H, split)      # gate_up
    dn = mk_group(H, I, split)             # down

    print("--- 1) factor forward == dense reconstruct, per expert ---")
    x = torch.randn(5, H, dtype=torch.float32)
    for e in range(n_exp):
        dense = core.reconstruct_group(group, expert_idx=e)     # (out, in)
        want = torch.nn.functional.linear(x, dense)
        # module's factor path
        m = loader.LittleBitExpertsModule(None)
        m.num_experts = n_exp
        m.gate_up_factors, m.gate_up_v_factors = group["U_packed"], group["V_packed"]
        m.gate_up_u1, m.gate_up_u2 = group["u1"], group["u2"]
        m.gate_up_v1, m.gate_up_v2 = group["v1"], group["v2"]
        m.gate_up_u_shape, m.gate_up_v_shape = tuple(group["U_shape"].tolist()), tuple(group["V_shape"].tolist())
        got = m._littlebit_linear(
            x, m.gate_up_group(e), m.gate_up_u_shape, m.gate_up_v_shape)
        d = float((got - want).abs().max())
        assert d < 1e-3, f"expert {e}: factor forward mismatch {d}"
        if e < 2:
            print(f"  expert {e}: max|factor - dense| = {d:.2e}")
    print("FACTOR_FORWARD_MATCHES_DENSE: True")

    print("\n--- 2) full expert forward vs dense reference (with top-k) ---")
    # act_fn = silu(gate)*up like Inkling2LoopSoftcappedSwiGLU
    import torch.nn.functional as F

    def act_fn(gate, up):
        return F.silu(gate) * up

    m = loader.LittleBitExpertsModule(None)
    m.num_experts = n_exp
    m.act_fn = act_fn
    groups = {"gate_up": group, "down": dn}
    for attr, g in (("gate_up", group), ("down", dn)):
        setattr(m, f"{attr}_factors", g["U_packed"])
        setattr(m, f"{attr}_v_factors", g["V_packed"])
        setattr(m, f"{attr}_u1", g["u1"])
        setattr(m, f"{attr}_u2", g["u2"])
        setattr(m, f"{attr}_v1", g["v1"])
        setattr(m, f"{attr}_v2", g["v2"])
        setattr(m, f"{attr}_u_shape", tuple(g["U_shape"].tolist()))
        setattr(m, f"{attr}_v_shape", tuple(g["V_shape"].tolist()))

    # dense reference using the SAME factors reconstructed densely
    n_tokens = 6
    hs = torch.randn(n_tokens, hidden)
    top_k = 3
    top_k_index = torch.randint(0, n_exp, (n_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(n_tokens, top_k), dim=-1)

    got = m(hs, top_k_index, top_k_weights)

    # reference: loop experts like upstream, using dense W_hat
    ref = torch.zeros_like(hs, dtype=torch.float32)
    for t in range(n_tokens):
        for k in range(top_k):
            e = int(top_k_index[t, k])
            w_gu = core.reconstruct_group(groups["gate_up"], expert_idx=e)
            gu_out = torch.nn.functional.linear(hs[t:t + 1], w_gu)
            gate, up = gu_out.chunk(2, dim=-1)
            h = act_fn(gate, up)
            w_dn = core.reconstruct_group(groups["down"], expert_idx=e)
            out = torch.nn.functional.linear(h, w_dn)
            ref[t] += out[0] * float(top_k_weights[t, k])
    d = float((got - ref).abs().max())
    print(f"  max|factor module - dense reference| = {d:.4f}")
    # bf16 accumulation over two factor matmuls; the reference uses fp32
    # dense matmuls of bf16 factors, so ~1e-2 relative is expected
    assert d < 5e-2, f"module forward mismatch {d}"

    print("\nFACTOR_EXPERTS_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
