#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="data/jmmlu_sample_qa.jsonl"
LOG_PATH="output/jmmlu_sample_results.jsonl"
MODEL_NAME="gemma3:4b"
OLLAMA_URL="http://localhost:11434"
LIMIT=100
SEED=42
NUM_PREDICT=64

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET_PATH="$2"; shift 2 ;;
    --log-file) LOG_PATH="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --url) OLLAMA_URL="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num-predict) NUM_PREDICT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

ZIP_DIR="data/jmmlu_raw"
ZIP_FILE="${ZIP_DIR}/JMMLU.zip"
EXTRACT_DIR="${ZIP_DIR}/extracted"
ZIP_URL="https://huggingface.co/datasets/nlp-waseda/JMMLU/resolve/main/JMMLU.zip"

mkdir -p "$ZIP_DIR" "$EXTRACT_DIR" "$(dirname "$DATASET_PATH")" "$(dirname "$LOG_PATH")"

if [[ ! -s "$ZIP_FILE" ]]; then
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

if [[ ! -s "$DATASET_PATH" ]]; then
  echo "Dataset missing or empty: $DATASET_PATH" >&2
  exit 1
fi

curl -fsS "${OLLAMA_URL%/}/api/tags" >/dev/null || {
  echo "Ollama not reachable at $OLLAMA_URL" >&2
  exit 1
}

python scripts/benchmark_speed.py \
  --dataset "$DATASET_PATH" \
  --model "$MODEL_NAME" \
  --url "$OLLAMA_URL" \
  --limit "$LIMIT" \
  --num-predict "$NUM_PREDICT" \
  --log-file "$LOG_PATH"