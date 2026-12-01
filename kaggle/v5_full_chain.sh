#!/usr/bin/env bash
# The whole v5 pipeline: compress the four layer chunks on the TPU, merge
# them, publish the artifact, then push the eval and LoRA kernels.
set -euo pipefail
cd /Users/debanjanbasu/MyProjects/p-gochi

echo "==> STAGE 1: compress the chunks"
./kaggle/v5_tpu_chain.sh

echo "==> STAGE 2: merge and publish"
./kaggle/v5_publish_merged.sh

# Kaggle validates a kernel's dataset_sources at push time.
echo "==> waiting for the dataset to become visible"
for _ in $(seq 1 40); do
  if ./kaggle/with_kaggle_auth.sh kaggle datasets list --mine \
       --search inkling2mini-v5 2>&1 | grep -q "littlebit2-inkling2mini-v5"; then
    echo "==> dataset is visible"
    break
  fi
  sleep 30
done

# The eval and LoRA kernels need a GPU, and the weekly GPU quota may be
# exhausted (the compressor runs on the TPU, so it does not touch it).
# Wait for the quota to refresh before pushing.
echo "==> waiting for the GPU quota"
.venv/bin/python - <<'PY'
import datetime, re, time
from kaggle.api.kaggle_api_extended import KaggleApi

def seconds(v):
    # Kaggle returns "21834.771659.0s" -- a number with two fractional
    # parts.  Take the leading numeric run.
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return float(m.group()) if m else 0.0

api = KaggleApi(); api.authenticate()
while True:
    q = api.quota_view().to_dict()
    used = seconds(q["gpuQuota"]["timeUsed"])
    allowed = seconds(q["gpuQuota"]["totalTimeAllowed"])
    if used < allowed:
        print(f"GPU quota available: {used/3600:.2f} h used of {allowed/3600:.1f} h")
        break
    rt = datetime.datetime.fromisoformat(q["quotaRefreshTime"].replace("Z", "+00:00"))
    now = datetime.datetime.now(datetime.timezone.utc)
    wait = max((rt - now).total_seconds(), 0) + 120
    print(f"GPU quota exhausted ({used/3600:.2f}/{allowed/3600:.1f} h); "
          f"refreshing in {wait/3600:.1f} h", flush=True)
    time.sleep(min(wait, 3600))
PY

echo "==> STAGE 3: push the eval kernel"
./kaggle/with_kaggle_auth.sh kaggle kernels push -p kaggle/inkling-eval-v5 \
  --accelerator NvidiaTeslaT4 2>&1 | tail -2

echo "==> STAGE 4: push the LoRA kernel"
./kaggle/with_kaggle_auth.sh kaggle kernels push -p kaggle/inkling-lora-v5 \
  --accelerator NvidiaTeslaT4 2>&1 | tail -2

echo "==> FULL_CHAIN_DONE"
