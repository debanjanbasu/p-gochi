# littlebit2-inkling2mini-lora (system-1 adapter)

Trained on Kaggle (kernel `debanjanbasuaus/littlebit2-inkling2mini-lora`) on the
published v4 hybrid artifact (`debanjanbasuaus/littlebit2-inkling2mini-v4`).

- format: `gochi-lora-v1`, rank 16, alpha 32
- targets: 120 (24 layers x {wq_du, wk_dv, wv_dv, wo_ud, wr_du})
- tensors: 240 (A+B), f32, 30.9 MB
- training: 40 steps, seq 128, wikitext-2 LM loss 5.875 -> 2.904
- `adapter.safetensors` sha256 (first 32): `35cebea5498abf3d02b09e6fc7988279`

Verified with `cargo run --release --example lora_smoke -- adapters/littlebit2-inkling2mini-lora`:
`LORA_SMOKE_OK`, max |y - reference| = 0.00e0.

Load it on demand: `serve --artifact <dir> --adapter-dir adapters/`.
