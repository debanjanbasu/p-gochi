//! Compare one real intN expert's Metal and threaded-CPU matvec performance.
//!
//! ```sh
//! cargo run --release --features metal --example bench_metal -- /tmp/v4_smoke/output
//! ```

#[cfg(all(feature = "metal", target_vendor = "apple"))]
use std::{path::Path, time::Instant};

#[cfg(all(feature = "metal", target_vendor = "apple"))]
use gochi_engine::{
    hybrid::HybridArtifact,
    metal::{
        MetalContext,
        intn::{IntnDeviceWeight, intn_matvec},
    },
    weights::{ExpertBank, WeightRef},
};

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/v4_smoke/output".into());
    let artifact = HybridArtifact::open(Path::new(&dir))?;
    let base = "model.llm.layers.6.mlp.experts.w13_weight";
    let bank = ExpertBank::load(&artifact, base)?;
    let expert = (0..bank.experts)
        .find(|&index| matches!(bank.codec(index), 2..=4))
        .ok_or("the selected bank has no int2/int3/int4 expert to benchmark")?;
    let reference = match bank.expert(expert)? {
        WeightRef::Intn(weight) => weight,
        _ => unreachable!("the expert index was selected by its intN codec"),
    };
    let x: Vec<f32> = (0..reference.cols)
        .map(|index| (index as f32 * 0.01).sin())
        .collect();

    // Context creation, shader compilation, and weight upload are excluded
    // from the timed calls. Each timed GPU call includes x upload, allocation,
    // dispatch, waitUntilCompleted, and output readback.
    let ctx = MetalContext::new()?;
    let device = IntnDeviceWeight::from_ref(&ctx, &reference)?;
    let gpu = intn_matvec(&ctx, &device, &x)?;
    let mut cpu = vec![0.0_f32; reference.rows];
    let mut group_sums = vec![0.0_f32; reference.cols / 64];
    reference.matvec_par(&x, &mut cpu, &mut group_sums);

    let max_abs = gpu
        .iter()
        .zip(&cpu)
        .map(|(gpu, cpu)| (gpu - cpu).abs())
        .fold(0.0_f32, f32::max);
    let tolerance_ok = gpu
        .iter()
        .zip(&cpu)
        .all(|(gpu, cpu)| (gpu - cpu).abs() <= 1e-4 * cpu.abs().max(1.0));

    const ITERS: usize = 30;
    let gpu_start = Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(intn_matvec(&ctx, &device, std::hint::black_box(&x))?);
    }
    let gpu_seconds = gpu_start.elapsed().as_secs_f64() / ITERS as f64;

    let cpu_start = Instant::now();
    for _ in 0..ITERS {
        reference.matvec_par(
            std::hint::black_box(&x),
            std::hint::black_box(&mut cpu),
            std::hint::black_box(&mut group_sums),
        );
    }
    let cpu_seconds = cpu_start.elapsed().as_secs_f64() / ITERS as f64;

    let stored_bytes = reference.stored_bytes() as f64;
    println!("artifact: {dir}");
    println!(
        "{base} expert {expert}: int{} {}x{}, {stored_bytes} stored bytes",
        reference.bits, reference.rows, reference.cols
    );
    println!("max abs difference: {max_abs:.6e} (documented tolerance satisfied: {tolerance_ok})");
    println!(
        "GPU: {:.3} ms/call, {:.2} GB/s effective weight-read throughput",
        gpu_seconds * 1e3,
        stored_bytes / gpu_seconds / 1e9
    );
    println!(
        "CPU matvec_par: {:.3} ms/call, {:.2} GB/s effective weight-read throughput",
        cpu_seconds * 1e3,
        stored_bytes / cpu_seconds / 1e9
    );
    println!("checksum (ignore): {:.6e}", black_box_sum(&cpu));
    Ok(())
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn black_box_sum(values: &[f32]) -> f32 {
    std::hint::black_box(values.iter().copied().sum())
}

#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
fn main() {
    eprintln!("bench_metal requires the `metal` feature and an Apple target");
}
