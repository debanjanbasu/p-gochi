#!/usr/bin/env bash
# Wait for the v5 compressor kernel to finish, then publish its output as a
# dataset and push the eval + LoRA kernels against it.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

KERNEL="debanjanbasuaus/littlebit2-inkling2mini-v5"
PULL_DIR="/tmp/v5_out"

echo "==> waiting for ${KERNEL}"
until ./kaggle/with_kaggle_auth.sh kaggle kernels status "${KERNEL}" 2>&1 \
      | grep -qE 'COMPLETE|ERROR|FAIL'; do
  sleep 120
done
echo "==> kernel finished"

./kaggle/with_kaggle_auth.sh kaggle kernels output "${KERNEL}" 2>&1 | tail -60
echo "==> kernel log above"

echo "==> downloading the kernel output"
rm -rf "${PULL_DIR}"
./kaggle/with_kaggle_auth.sh kaggle kernels output "${KERNEL}" -p "${PULL_DIR}" 2>&1 | tail -3
ls -la "${PULL_DIR}"

echo "==> publishing the dataset"
./kaggle/with_kaggle_auth.sh ./kaggle/publish_v5.sh "${PULL_DIR}"

# Kaggle validates a kernel's dataset_sources at PUSH time, so the dataset
# has to be visible before the eval and LoRA kernels can reference it.
echo "==> waiting for the dataset to become visible"
for _ in $(seq 1 30); do
  if ./kaggle/with_kaggle_auth.sh kaggle datasets list --mine \
       --search inkling2mini-v5 2>&1 | grep -q "littlebit2-inkling2mini-v5"; then
    echo "==> dataset is visible"
    break
  fi
  sleep 30
done

echo "==> pushing the eval kernel"
./kaggle/with_kaggle_auth.sh kaggle kernels push -p kaggle/inkling-eval-v5 \
  --accelerator NvidiaTeslaT4 2>&1 | tail -2

echo "==> pushing the LoRA kernel"
./kaggle/with_kaggle_auth.sh kaggle kernels push -p kaggle/inkling-lora-v5 \
  --accelerator NvidiaTeslaT4 2>&1 | tail -2

echo "==> CHAIN_DONE"
