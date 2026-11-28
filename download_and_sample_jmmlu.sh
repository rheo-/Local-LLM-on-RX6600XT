#!/usr/bin/env bash
set -euo pipefail

ZIP_URL="https://huggingface.co/datasets/nlp-waseda/JMMLU/resolve/main/JMMLU.zip"
ZIP_DIR="data/jmmlu_raw"
ZIP_FILE="${ZIP_DIR}/JMMLU.zip"
EXTRACT_DIR="${ZIP_DIR}/extracted"

LIMIT=100
SEED=42
DATASET_PATH="data/jmmlu_sample_qa_${LIMIT}_${SEED}.jsonl"

mkdir -p "$ZIP_DIR" "$EXTRACT_DIR" "$(dirname "$DATASET_PATH")"

if [[ ! -s "$ZIP_FILE" ]]; then
  echo "Downloading JMMLU dataset from $ZIP_URL..."
  wget -L -O "$ZIP_FILE" "$ZIP_URL"
fi

if [[ ! -s "$DATASET_PATH" ]]; then
  python scripts/prepare_dataset.py \
    --zip-path "$ZIP_FILE" \
    --extract-dir "$EXTRACT_DIR" \
    --output "$DATASET_PATH" \
    --limit "$LIMIT" \
    --seed "$SEED"
fi

echo "Dataset prepared at: $DATASET_PATH"