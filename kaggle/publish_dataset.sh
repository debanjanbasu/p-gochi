#!/usr/bin/env bash
# Publish the compressed LittleBit-2 artifact as a Kaggle dataset.
#
# Usage: ./publish_dataset.sh <output_dir> <dataset_slug> [version_notes]
#
# The output dir must contain the LittleBit safetensors shards, the index,
# manifest.json, littlebit_config.json and the copied config/tokenizer files.
set -euo pipefail

OUT_DIR="${1:?usage: publish_dataset.sh <output_dir> <dataset_slug> [notes]}"
SLUG="${2:?usage: publish_dataset.sh <output_dir> <dataset_slug> [notes]}"
NOTES="${3:-LittleBit 2 compressed artifact}"

echo "==> preparing dataset metadata for ${SLUG}"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# Copy the artifact (the working dir may contain other files we do not want).
cp -a "${OUT_DIR}/." "${TMP}/"

cat > "${TMP}/dataset-metadata.json" <<EOF
{
  "title": "${SLUG}",
  "id": "${SLUG}",
  "licenses": [{"name": "other", "url": "https://huggingface.co/Qwen/Qwen3.8-Flash-Next"}],
  "keywords": ["littlebit", "quantization", "qwen", "compression"],
  "subtitle": "Qwen3.8-Flash-Next compressed to LittleBit 2 (sub-1-bit)",
  "description": "SamsungLabs/LittleBit-2 (Joint-ITQ) compression of Qwen/Qwen3.8-Flash-Next. See manifest.json for the measured artifact size and effective bits per weight.",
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
