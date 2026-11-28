//! Smoke test: load a gochi-lora-v1 adapter and check the delta math.
use std::path::Path;
use gochi_engine::lora;
use gochi_engine::model::{DenseMat, Project};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "/tmp/lora_smoke".into());
    let ad = lora::load(Path::new(&dir))?;
    println!("loaded adapter: {} targets, alpha={} r={}", ad.targets.len(), ad.alpha, ad.r);
    for t in &ad.targets {
        println!("  target {} rank={} in={} out={}", t.tensor, t.rank, t.in_features, t.out_features);
        let (l, slot) = lora::map_target(&t.tensor)?.unwrap();
        println!("    -> layer {l} slot {slot:?}");
    }
    // Numeric check: LoraProject output == base.project(x) + (alpha/r) * B@(A@x)
    let t = &ad.targets[0];
    let base = DenseMat { rows: t.out_features, cols: t.in_features,
        data: vec![0.5f32; t.out_features * t.in_features] };
    let x: Vec<f32> = (0..t.in_features).map(|i| i as f32 * 0.1).collect();
    let proj = lora::LoraProject::new(Box::new(base.clone()), std::sync::Arc::new(ad.clone()), 0);
    let y = proj.project(&x);
    // reference
    let mut ax = vec![0.0f32; t.rank];
    for r in 0..t.rank {
        ax[r] = (0..t.in_features).map(|c| t.a[r * t.in_features + c] * x[c]).sum();
    }
    let scale = t.alpha / t.rank as f32;
    let mut refv = base.project(&x);
    for o in 0..t.out_features {
        let d: f32 = (0..t.rank).map(|r| t.b[o * t.rank + r] * ax[r]).sum::<f32>() * scale;
        refv[o] += d;
    }
    let maxdiff = y.iter().zip(&refv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("max |y - reference| = {maxdiff:.2e}");
    assert!(maxdiff < 1e-4, "LoRA delta mismatch");
    println!("LORA_SMOKE_OK");
    Ok(())
}
