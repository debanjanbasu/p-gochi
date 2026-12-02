#!/usr/bin/env bash
# Compress the Inkling-2-Mini source locally, in four layer chunks, and
# merge them into one artifact.
#
# The chunks mirror the Kaggle plan (6 layers each) so that each run is
# short enough to survive a restart, and so the merge path is the same
# one the Kaggle chunks use.
#
# The source is downloaded once into LB_DL and reused by every chunk.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

DL="${LB_DL:-/tmp/inkling_src}"
ROOT="${LB_ROOT:-/tmp/lb_full}"
PY=".venv/bin/python"
COMPRESS="kaggle/inkling-compress-v5/compress.py"

mkdir -p "${ROOT}"

for spec in "t0 0-5" "t1 6-11" "t2 12-17" "t3 18-23"; do
  tag="${spec%% *}"
  layers="${spec##* }"
  out="${ROOT}/${tag}"
  echo "==> chunk ${tag}: layers ${layers} -> ${out}"
  rm -rf "${out}"
  mkdir -p "${out}"
  LB_OUT="${out}/output" \
  LB_WORK="${out}" \
  LB_DL="${DL}" \
  LB_SKIP_SETUP=1 \
  HF_XET_HIGH_PERFORMANCE=1 \
  ${PY} "${COMPRESS}" --layers "${layers}" \
      --zstd_level 22 --zstd_threads 0 --zstd_chunk_mb 32 \
      --train_zstd_dict
  ls -la "${out}/output"
done

echo "==> ALL LOCAL CHUNKS DONE"
