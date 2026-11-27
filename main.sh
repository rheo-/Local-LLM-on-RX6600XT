#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="data/jmmlu_sample_qa.jsonl"
OUT_DIR="output"
OLLAMA_URL="http://localhost:11434"
LIMIT=100
SEED=42
NUM_PREDICT=64
MODELS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET_PATH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --model|--models)
      IFS=',' read -ra split_models <<< "$2"
      for m in "${split_models[@]}"; do
        m_trimmed="${m#"${m%%[![:space:]]*}"}"
        m_trimmed="${m_trimmed%"${m_trimmed##*[![:space:]]}"}"
        [[ -n "$m_trimmed" ]] && MODELS+=("$m_trimmed")
      done
      shift 2
      ;;
    --url) OLLAMA_URL="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --num-predict) NUM_PREDICT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=("gemma3:4b")
fi

ZIP_DIR="data/jmmlu_raw"
ZIP_FILE="${ZIP_DIR}/JMMLU.zip"
EXTRACT_DIR="${ZIP_DIR}/extracted"
ZIP_URL="https://huggingface.co/datasets/nlp-waseda/JMMLU/resolve/main/JMMLU.zip"
SCOREBOARD_FILE="${OUT_DIR}/scoreboard.jsonl"

mkdir -p "$ZIP_DIR" "$EXTRACT_DIR" "$(dirname "$DATASET_PATH")" "$OUT_DIR"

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

for model in "${MODELS[@]}"; do
  safe_name="${model//[:\/ ]/_}"
  log_file="${OUT_DIR}/${safe_name}_results.jsonl"
  summary_file="${OUT_DIR}/${safe_name}_summary.json"

  python scripts/benchmark_speed.py \
    --dataset "$DATASET_PATH" \
    --model "$model" \
    --url "$OLLAMA_URL" \
    --limit "$LIMIT" \
    --num-predict "$NUM_PREDICT" \
    --log-file "$log_file" \
    --summary-file "$summary_file" \
    --scoreboard-file "$SCOREBOARD_FILE"
done