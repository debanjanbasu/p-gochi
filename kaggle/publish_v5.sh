#!/usr/bin/env bash
# Publish the v5 artifact (produced by the littlebit2-inkling2mini-v5 kernel)
# as a Kaggle dataset.
#
# Usage: ./publish_v5.sh <output_dir> [notes]
set -euo pipefail

OUT_DIR="${1:?usage: publish_v5.sh <output_dir> [notes]}"
SLUG="debanjanbasuaus/littlebit2-inkling2mini-v5"
NOTES="${2:-v5: NVFP4 dense + int3 g128 byte-layout experts + rank-16 residual, zstd-22 (19.53GB source -> ~9GB)}"

echo "==> dataset contents:"
ls -la "${OUT_DIR}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
cp -a "${OUT_DIR}/." "${TMP}/"

cat > "${TMP}/dataset-metadata.json" <<META
{
  "title": "littlebit2-inkling2mini-v5",
  "id": "${SLUG}",
  "licenses": [{"name": "other", "url": "https://huggingface.co/thinkingmachines/Inkling-2-Mini"}],
  "keywords": ["littlebit", "quantization", "inkling", "compression", "int3", "nvfp4"],
  "subtitle": "Inkling-2-Mini: NVFP4 dense + int3 byte-layout experts",
  "description": "Compressed thinkingmachines/Inkling-2-Mini. Dense 2-D weights stay NVFP4; the routed experts are decoded from their stored NVFP4 form and re-encoded as int3 with a 128-value group, one code per byte so zstd can reach the code entropy. A rank-16 residual keeps the dense tensors near-lossless. The MTP drafter head is compressed separately. See manifest.json for the measured sizes and per-tensor cosine.",
  "resources": [{"path": "manifest.json", "description": "Compression report: size, bits/weight, per-tensor stats"}]
}
META

echo "==> publishing ${SLUG}"
if kaggle datasets status "${SLUG}" >/dev/null 2>&1; then
  kaggle datasets version -m "${NOTES}" -p "${TMP}" --dir-mode tar
else
  kaggle datasets create -p "${TMP}" --dir-mode tar
fi

echo "==> verifying the published dataset"
kaggle datasets files "${SLUG}"
