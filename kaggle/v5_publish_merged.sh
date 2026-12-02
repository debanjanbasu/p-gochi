#!/usr/bin/env bash
# Merge the four local v5 layer chunks into one artifact and publish it
# as a Kaggle dataset.
#
# The chunks are the `output/` directories of the four local compressor
# runs (t0 = layers 0-5, t1 = 6-11, t2 = 12-17, t3 = 18-23).  Each
# holds one or more zstd-compressed shards plus an index and a manifest.
#
# The merge works on the DECOMPRESSED shards, because the merged index
# has to point every tensor at the shard that holds it, and the shard
# names have to be unique across chunks.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

ROOT="${LB_ROOT:-/tmp/lb_full}"
MERGED="${MERGED_DIR:-/tmp/v5_merged}"
PY=".venv/bin/python"

rm -rf "${MERGED}"
mkdir -p "${MERGED}"

echo "==> decompressing the chunk shards"
for tag in t0 t1 t2 t3; do
  d="${ROOT}/${tag}/output"
  if [ ! -d "${d}" ]; then
    echo "!! missing chunk ${d}" >&2
    exit 1
  fi
  "${PY}" - "$d" <<'PYEOF'
import glob, os, sys
import zstandard as zstd
d = sys.argv[1]
for z in sorted(glob.glob(os.path.join(d, "*.zst"))):
    raw = z[:-4]
    print(f"  {os.path.basename(z)} -> {os.path.basename(raw)}")
    dp = os.path.join(d, "zstd.dict")
    dctx = zstd.ZstdDecompressor()
    if os.path.exists(dp):
        dctx = zstd.ZstdDecompressor(
            dict_data=zstd.ZstdCompressionDict(open(dp, "rb").read()))
    with open(z, "rb") as f, open(raw, "wb") as w:
        with dctx.stream_reader(f) as r:
            while True:
                chunk = r.read(1 << 24)
                if not chunk:
                    break
                w.write(chunk)
    os.remove(z)
PYEOF
done

echo "==> merging"
"${PY}" kaggle/inkling-compress-v5/merge_chunks.py "${MERGED}" \
  "${ROOT}/t0/output" "${ROOT}/t1/output" \
  "${ROOT}/t2/output" "${ROOT}/t3/output"

# The aux files (config, tokenizer) come from any chunk.
for f in config.json generation_config.json hf_quant_config.json tokenizer.json \
         tokenizer_config.json special_tokens_map.json chat_template.jinja \
         processor_config.json vocab.json merges.txt; do
  for tag in t0 t1 t2 t3; do
    if [ -f "${ROOT}/${tag}/output/${f}" ]; then
      cp "${ROOT}/${tag}/output/${f}" "${MERGED}/"
      break
    fi
  done
done

# The MTP head: the compressor writes it on every run, so take the
# first one found.
for tag in t0 t1 t2 t3; do
  if [ -f "${ROOT}/${tag}/output/mtp.safetensors.zst" ]; then
    cp "${ROOT}/${tag}/output/mtp.safetensors.zst" "${MERGED}/"
    echo "==> MTP head from ${tag}"
    break
  fi
done

ls -la "${MERGED}"
du -sh "${MERGED}"

echo "==> publishing"
./kaggle/with_kaggle_auth.sh ./kaggle/publish_v5.sh "${MERGED}"

echo "==> PUBLISH_DONE"
