//! Verify the LittleBit-2 artifact loads and report per-module memory.
//!
//! Usage: `cargo run --release --example dump_raw -- [artifact.safetensors]`
//! Defaults to `/tmp/lb2final/output/littlebit-00001.safetensors`.

use std::time::Instant;

use gochi_engine::artifact::LittleBitArtifact;
use gochi_engine::inkling::InklingEngine;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/lb2final/output/littlebit-00001.safetensors".into());
    let path = std::path::PathBuf::from(path);
    println!("artifact: {}", path.display());

    // 1. Raw header audit (no decode).
    let t0 = Instant::now();
    let artifact = LittleBitArtifact::open(&path).expect("artifact open");
    println!("header parse: {:.2?}", t0.elapsed());
    println!("tensors in header: {}", artifact.tensors.len());
    let packed = artifact.keys_with_suffix("_packed").len();
    let shape_t = artifact.keys_with_suffix("_shape").len();
    let scales = ["u1", "u2", "v1", "v2"]
        .iter()
        .map(|s| artifact.keys_with_suffix(&format!(".{s}")).len())
        .sum::<usize>();
    println!("  packed: {packed}, shapes: {shape_t}, scale vectors: {scales}");

    // 2. Full decode + forward smoke.
    let t0 = Instant::now();
    let engine = InklingEngine::open(&path).expect("engine open");
    println!("engine load (full decode): {:.2?}", t0.elapsed());
    println!(
        "layers: {} | embed [out={}, in={}, latent={}]",
        engine.layers.len(),
        engine.embed.out_features,
        engine.embed.in_features,
        engine.embed.latent
    );

    // 3. One factorized matvec per module to time the hot path.
    let x = vec![0.01_f32; engine.dims.hidden];
    let t0 = Instant::now();
    let y = engine.embed.forward(&x);
    println!(
        "embed matvec [out={}, s={}]: {:.2?} (out len {})",
        engine.embed.out_features,
        engine.embed.latent,
        t0.elapsed(),
        y.len()
    );
    let l0 = &engine.layers[0];
    let t0 = Instant::now();
    let _ = l0.wq_du.forward(&x);
    println!("wq_du matvec [out={}, s={}]: {:.2?}", l0.wq_du.out_features, l0.wq_du.latent, t0.elapsed());
    let e0 = &l0.experts_w13[0];
    let t0 = Instant::now();
    let _ = e0.forward(&x);
    println!("expert w13[0] matvec [out={}, s={}]: {:.2?}", e0.out_features, e0.latent, t0.elapsed());
}
