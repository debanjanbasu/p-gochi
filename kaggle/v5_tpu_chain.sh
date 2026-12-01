#!/usr/bin/env bash
# Run the four v5 layer chunks sequentially on the TPU.
#
# Kaggle allows only one TPU session at a time, so the chunks cannot run
# in parallel.  Each chunk compresses six transformer layers, which is
# well inside the 12 h session limit, and all four fit in the 20 h
# weekly TPU quota.
#
# The chunks are merged afterwards by merge_chunks.py into one artifact.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

CHUNKS=(t0 t1 t2 t3)

for tag in "${CHUNKS[@]}"; do
  slug="debanjanbasuaus/littlebit2-inkling2mini-v5-${tag}"
  status="$(./kaggle/with_kaggle_auth.sh kaggle kernels status "${slug}" 2>&1 | tail -1)"
  if echo "${status}" | grep -qE "RUNNING|QUEUED"; then
    echo "==> ${slug} is already queued or running; waiting for it"
  else
    echo "==> pushing ${slug}"
    ./kaggle/with_kaggle_auth.sh kaggle kernels push -p "kaggle/inkling-compress-v5-${tag}" \
      --accelerator TpuV5E8 2>&1 | tail -2
  fi

  echo "==> waiting for ${slug}"
  until ./kaggle/with_kaggle_auth.sh kaggle kernels status "${slug}" 2>&1 \
        | grep -qE 'COMPLETE|ERROR|FAIL'; do
    sleep 120
  done
  ./kaggle/with_kaggle_auth.sh kaggle kernels status "${slug}" 2>&1 | tail -1
  ./kaggle/with_kaggle_auth.sh kaggle kernels output "${slug}" 2>&1 | tail -25
done

echo "==> ALL CHUNKS DONE"
