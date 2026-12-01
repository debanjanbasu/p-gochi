#!/usr/bin/env bash
# Download the four v5 layer chunks, merge them into one artifact, and
# publish it as a Kaggle dataset.
#
# The chunks are the `output/` directories of the four TPU compressor
# kernels (littlebit2-inkling2mini-v5-t0..t3).  Each one holds a
# zstd-compressed shard; merge_chunks.py combines the shards, indexes and
# manifests.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

WORK="/tmp/v5_chunks"
MERGED="/tmp/v5_merged"
SLUG="debanjanbasuaus/littlebit2-inkling2mini-v5"

rm -rf "${WORK}" "${MERGED}"
mkdir -p "${WORK}"

for tag in t0 t1 t2 t3; do
  slug="debanjanbasuaus/littlebit2-inkling2mini-v5-${tag}"
  d="${WORK}/${tag}"
  echo "==> downloading ${slug}"
  mkdir -p "${d}"
  ./kaggle/with_kaggle_auth.sh kaggle kernels output "${slug}" -p "${d}" 2>&1 | tail -2
  ls -la "${d}"
done

echo "==> decompressing the chunk shards"
# Each chunk's shard is zstd-22 compressed.  merge_chunks.py works on
# plain safetensors, so decompress each one next to it.
.venv/bin/python - <<'PY'
import glob, os, zstandard as zstd
for z in sorted(glob.glob("/tmp/v5_chunks/*/*.zst")):
    raw = z[:-4]
    print(f"  {os.path.basename(z)} -> {os.path.basename(raw)}")
    dctx = zstd.ZstdDecompressor()
    dp = os.path.join(os.path.dirname(z), "zstd.dict")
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
PY

echo "==> merging"
.venv/bin/python kaggle/inkling-compress-v5/merge_chunks.py "${MERGED}" \
  "${WORK}"/t0 "${WORK}"/t1 "${WORK}"/t2 "${WORK}"/t3

# The aux files (config, tokenizer) come from any chunk.
for f in config.json generation_config.json hf_quant_config.json tokenizer.json \
         tokenizer_config.json special_tokens_map.json chat_template.jinja \
         vocab.json merges.txt; do
  for d in "${WORK}"/*/; do
    if [ -f "${d}${f}" ]; then
      cp "${d}${f}" "${MERGED}/"
      break
    fi
  done
done

# The MTP head: whichever chunk compressed it.  The compressor writes it
# on every run, so take the first one found.
for d in "${WORK}"/*/; do
  if [ -f "${d}mtp.safetensors.zst" ]; then
    cp "${d}mtp.safetensors.zst" "${MERGED}/"
    echo "==> MTP head from ${d}"
    break
  fi
done

ls -la "${MERGED}"
du -sh "${MERGED}"

echo "==> publishing ${SLUG}"
./kaggle/with_kaggle_auth.sh ./kaggle/publish_v5.sh "${MERGED}"

echo "==> PUBLISH_DONE"
