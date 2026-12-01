//! A/B probe: load one layer's MoE expert `w13`/`w2` from a hybrid artifact
//! dir, run the ANE FFN delegate vs the CPU FFN on 256 rows of synthetic
//! activations, and print the resulting [`AneDecision`].
//!
//! Usage: `cargo run --example ane_probe -- <artifact-dir> [layer] [expert]`
//!
//! Builds without the `metal` feature (required-features = []): on non-Apple
//! hosts, or when the private AppleNeuralEngine framework is unavailable, the
//! ANE side reports `Err` and the probe prints a disabled decision — that
//! fallback path is the expected behavior off-ANE hardware.

use std::time::Instant;

use gochi_engine::ane::{relative_difference, AneDecision, AneFfn, AneFfnDims, AneFfnWeights, GATE_SOFTCAP};
use gochi_engine::hybrid::HybridArtifact;
use gochi_engine::ops::expert_activation;
use gochi_engine::weights::ExpertBank;

const HIDDEN: usize = 2304;
const INTER: usize = 7168;
const ROWS: usize = 256;

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or_else(|| {
        eprintln!("usage: ane_probe <artifact-dir> [layer] [expert]");
        std::process::exit(2);
    });
    let layer: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let expert: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    let artifact = HybridArtifact::open(std::path::Path::new(&dir)).unwrap_or_else(|e| {
        eprintln!("ane_probe: cannot open artifact {dir}: {e}");
        std::process::exit(2);
    });
    let base13 = format!("model.llm.layers.{layer}.mlp.experts.w13_weight");
    let base2 = format!("model.llm.layers.{layer}.mlp.experts.w2_weight");
    let bank13 = ExpertBank::load(&artifact, &base13).unwrap_or_else(|e| {
        eprintln!("ane_probe: {base13}: {e}");
        std::process::exit(2);
    });
    let bank2 = ExpertBank::load(&artifact, &base2).unwrap_or_else(|e| {
        eprintln!("ane_probe: {base2}: {e}");
        std::process::exit(2);
    });
    println!(
        "artifact={dir} layer={layer} expert={expert} experts={} w13=[{}, {}] w2=[{}, {}]",
        bank13.experts, bank13.out_features, bank13.in_features, bank2.out_features, bank2.in_features
    );

    // Decode the expert's gate/up (deinterleaved from w13) and down (w2) into
    // fp16 buffers for the ANE, and dense f32 for the CPU reference.
    let w13 = bank13.expert(expert).expect("w13 expert");
    let w2 = bank2.expert(expert).expect("w2 expert");
    let z_dense = w13.to_dense();
    let gate: Vec<f32> = (0..INTER).map(|j| z_dense[2 * j]).collect();
    let up: Vec<f32> = (0..INTER).map(|j| z_dense[2 * j + 1]).collect();
    let down = w2.to_dense();
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect()
    };
    let weights = AneFfnWeights {
        gate: to_f16(&gate),
        up: to_f16(&up),
        down: to_f16(&down),
        softcap: GATE_SOFTCAP,
    };

    // 256 rows of synthetic activations (deterministic LCG, small magnitude).
    let mut x = vec![0.0_f32; ROWS * HIDDEN];
    let mut state = 0x1234_5678_u64;
    for v in &mut x {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *v = ((state >> 33) as f32 / (1u64 << 31) as f32 - 1.0) * 0.5;
    }

    // CPU reference FFN for all rows.
    let cpu_start = Instant::now();
    let mut cpu_out = vec![0.0_f32; ROWS * HIDDEN];
    for r in 0..ROWS {
        let xr = &x[r * HIDDEN..(r + 1) * HIDDEN];
        // gate/up matvec: gm[j] = gate row j . x
        let mut gm = vec![0.0_f32; INTER];
        let mut um = vec![0.0_f32; INTER];
        for j in 0..INTER {
            let mut ga = 0.0;
            let mut ua = 0.0;
            for c in 0..HIDDEN {
                ga += gate[j * HIDDEN + c] * xr[c];
                ua += up[j * HIDDEN + c] * xr[c];
            }
            gm[j] = ga;
            um[j] = ua;
        }
        let act: Vec<f32> = gm.iter().zip(&um).map(|(&gv, &uv)| expert_activation(gv, uv)).collect();
        for o in 0..HIDDEN {
            let mut acc = 0.0;
            for j in 0..INTER {
                acc += down[o * INTER + j] * act[j];
            }
            cpu_out[r * HIDDEN + o] = acc;
        }
    }
    let gpu_ms = cpu_start.elapsed().as_secs_f32() * 1000.0;

    // ANE side: spawn the compile, poll to completion, then run.
    let dims = AneFfnDims { hidden: HIDDEN, inter: INTER, rows: ROWS };
    let mut ane = AneFfn::spawn(dims, weights).expect("spawn");
    let ane_start = Instant::now();
    let ready = loop {
        match ane.poll_ready() {
            Some(r) => break r,
            None => std::thread::sleep(std::time::Duration::from_millis(10)),
        }
    };
    let ane_ms = ane_start.elapsed().as_secs_f32() * 1000.0;
    let x_f16: Vec<u8> = x.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    let ane_out = match ready {
        Ok(()) => ane.run(&x_f16, ROWS).ok(),
        Err(reason) => {
            println!("ane: compile failed ({reason}); falling back to GPU/CPU");
            None
        }
    };
    let rel_err = match &ane_out {
        Some(bytes) => {
            let ane_f32: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from(half::f16::from_le_bytes(*b)))
                .collect();
            relative_difference(&cpu_out, &ane_f32) as f32
        }
        None => f32::INFINITY,
    };
    let decision = AneDecision::measure(ane_ms, gpu_ms, rel_err);
    println!(
        "decision: enabled={} ane_ms={:.3} gpu_ms={:.3} rel_err={:.6}",
        decision.enabled, decision.ane_ms, decision.gpu_ms, decision.rel_err
    );
    if !decision.enabled {
        println!("ane_probe: ANE not used; caller falls back to the GPU/CPU FFN path");
    }
}
