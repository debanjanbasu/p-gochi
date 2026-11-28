//! Measure real lossless savings on the artifact's verbatim + scale tensors.

use std::collections::BTreeMap;

fn main() {
    let path = "/tmp/lb2final/output/littlebit-00001.safetensors";
    let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(path).unwrap()).unwrap() };
    let n = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
    let hdr: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&map[8..8 + n]).unwrap();
    let payload = 8 + n;
    let mut total_raw = 0usize;
    let mut total_zstd = 0usize;
    let mut total_shuf = 0usize;
    let mut count = 0usize;
    for (name, te) in &hdr {
        if name == "__metadata__" {
            continue;
        }
        let dtype = te["dtype"].as_str().unwrap_or("");
        if !matches!(dtype, "BF16" | "F32" | "I64") || name.ends_with("_shape") {
            continue;
        }
        let offs = te["data_offsets"].as_array().unwrap();
        let s = payload + offs[0].as_u64().unwrap() as usize;
        let e = payload + offs[1].as_u64().unwrap() as usize;
        let data = &map[s..e];
        let plain = zstd::stream::encode_all(data, 19).unwrap();
        let n4 = data.len() / 4;
        let mut planes = vec![0_u8; data.len()];
        let (p0, rest) = planes.split_at_mut(n4);
        let (p1, rest) = rest.split_at_mut(n4);
        let (p2, p3) = rest.split_at_mut(n4);
        for j in 0..n4 {
            p0[j] = data[j * 4];
            p1[j] = data[j * 4 + 1];
            p2[j] = data[j * 4 + 2];
            p3[j] = data[j * 4 + 3];
        }
        let shuf = zstd::stream::encode_all(planes.as_slice(), 19).unwrap();
        total_raw += data.len();
        total_zstd += plain.len();
        total_shuf += shuf.len();
        count += 1;
    }
    println!("verbatim+scale tensors: {count}");
    println!(
        "raw: {:.1} MB | zstd: {:.1} MB | shuffle4+zstd: {:.1} MB",
        total_raw as f64 / 1e6,
        total_zstd as f64 / 1e6,
        total_shuf as f64 / 1e6
    );
    println!(
        "savings vs raw: {:.1}% (plain) / {:.1}% (shuffled)",
        100.0 * (1.0 - total_zstd as f64 / total_raw as f64),
        100.0 * (1.0 - total_shuf as f64 / total_raw as f64)
    );
}
