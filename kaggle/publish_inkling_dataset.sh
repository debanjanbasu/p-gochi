#!/usr/bin/env bash
# Publish the corrected LittleBit-2 Inkling-2-Mini artifact as a Kaggle dataset.
#
# Usage: ./publish_dataset.sh <output_dir> <dataset_slug> [version_notes]
set -euo pipefail

OUT_DIR="${1:?usage: publish_dataset.sh <output_dir> <dataset_slug> [notes]}"
SLUG="${2:?usage: publish_dataset.sh <output_dir> <dataset_slug> [notes]}"
NOTES="${3:-LittleBit 2 compressed artifact (decoded NVFP4/MXFP8 experts)}"

echo "==> preparing dataset metadata for ${SLUG}"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

cp -a "${OUT_DIR}/." "${TMP}/"

cat > "${TMP}/dataset-metadata.json" <<EOF
{
  "title": "${SLUG}",
  "id": "${SLUG}",
  "licenses": [{"name": "other", "url": "https://huggingface.co/thinkingmachines/Inkling-2-Mini"}],
  "keywords": ["littlebit", "quantization", "inkling", "compression"],
  "subtitle": "Inkling-2-Mini compressed to LittleBit 2 (sub-1-bit)",
  "description": "SamsungLabs/LittleBit-2 (Joint-ITQ) compression of thinkingmachines/Inkling-2-Mini. The routed experts are decoded from their stored NVFP4/MXFP8 form before decomposition. See manifest.json for the measured artifact size and effective bits per weight.",
  "resources": [{"path": "manifest.json", "description": "Compression report: size, bits/weight, per-tensor stats"}]
}
EOF

echo "==> dataset contents:"
ls -la "${TMP}"

if kaggle datasets status "${SLUG}" >/dev/null 2>&1; then
  echo "==> dataset exists; creating a new version"
  kaggle datasets version -m "${NOTES}" -p "${TMP}" --dir-mode tar
else
  echo "==> creating the dataset"
  kaggle datasets create -p "${TMP}" --dir-mode tar
fi

echo "==> verifying the published dataset"
kaggle datasets files "${SLUG}"
