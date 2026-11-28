//! Benchmark the real hot path: per-expert intN/NVFP4 matvec on a v4 artifact.
//!
//! ```sh
//! cargo run --release --example bench_matvec -- /tmp/v4_smoke/output
//! ```
//!
//! Reports per-expert decode throughput and, from the measured bytes touched,
//! the implied ceiling on MoE decode tokens/sec for this machine.

use std::path::Path;
use std::time::Instant;

use gochi_engine::hybrid::HybridArtifact;
use gochi_engine::weights::{ExpertBank, dense_nvfp4};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "/tmp/v4_smoke/output".into());
    let artifact = HybridArtifact::open(Path::new(&dir))?;
    println!("artifact: {dir}");
    println!("  tensors: {}", artifact.source_names().len());
    println!("  payload: {:.3} GB", artifact.total_payload_bytes() as f64 / 1e9);

    let which = std::env::args().nth(2).unwrap_or_else(|| "w13".into());
    let base = format!("model.llm.layers.6.mlp.experts.{which}_weight");
    let bank = ExpertBank::load(&artifact, &base)?;
    println!(
        "bank {base}: {} experts of {}x{}",
        bank.experts, bank.out_features, bank.in_features
    );

    let x: Vec<f32> = (0..bank.in_features).map(|i| (i as f32 * 0.01).sin()).collect();

    // Warm up and validate shapes on expert 0.
    let y = bank.matvec(0, &x)?;
    println!("expert 0: codec={} y.len={} y[0..3]={:?}", bank.codec(0), y.len(), &y[..3]);
    let bytes0 = bank.expert_bytes(0)?;
    println!("expert 0 stored bytes: {bytes0}");

    let experts_to_test = 8;
    let iters = 20;
    let parallel = std::env::var("PAR").is_ok();
    let mut total_bytes = 0_usize;
    let start = Instant::now();
    let mut checksum = 0.0_f32;
    for _ in 0..iters {
        for e in 0..experts_to_test {
            let w = bank.expert(e)?;
            let mut y = vec![0.0_f32; bank.out_features];
            let mut scratch = vec![0.0_f32; bank.in_features / 64];
            if parallel {
                if let gochi_engine::weights::WeightRef::Intn(v) = w {
                    v.matvec_par(&x, &mut y, &mut scratch);
                } else {
                    y = w.matvec(&x);
                }
            } else {
                y = w.matvec(&x);
            }
            checksum += y[0];
        }
    }
    let elapsed = start.elapsed();
    for e in 0..experts_to_test {
        total_bytes += bank.expert_bytes(e)?;
    }
    let matvecs = iters * experts_to_test;
    let per_call = elapsed.as_secs_f64() / matvecs as f64;
    let macs = bank.out_features * bank.in_features;
    println!(
        "intN/NVFP4 matvec: {:.3} ms/expert  ({:.2} GMAC/s, {:.2} GB/s effective)",
        per_call * 1e3,
        macs as f64 / per_call / 1e9,
        (total_bytes / experts_to_test) as f64 / per_call / 1e9
    );
    // A decode step routes 8 experts through both banks on every layer pass.
    // Inkling runs 24 layers with a 12-layer core looped 3x => 36 layer passes.
    let layer_passes = 36.0;
    let per_token = per_call * 2.0 * 8.0 * layer_passes;
    println!(
        "projected MoE-only cost: {:.1} ms/token => {:.2} tok/s (single-threaded, CPU)",
        per_token * 1e3,
        1.0 / per_token
    );
    println!("checksum (ignore): {checksum}");

    // Dense NVFP4 path, e.g. the layer-6 router gate.
    if let Ok(gate) = dense_nvfp4(&artifact, "model.llm.layers.6.mlp.gate.weight") {
        let gx: Vec<f32> = (0..gate.cols).map(|i| (i as f32 * 0.02).cos()).collect();
        let t = Instant::now();
        let mut n = 0;
        let mut acc = 0.0;
        while t.elapsed().as_secs_f64() < 1.0 {
            acc += gate.matvec(&gx)[0];
            n += 1;
        }
        println!(
            "dense NVFP4 gate {}x{}: {:.3} ms/call (n={n}, acc={acc})",
            gate.rows,
            gate.cols,
            t.elapsed().as_secs_f64() / n as f64 * 1e3
        );
    }
    Ok(())
}
