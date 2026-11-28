#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="data/jmmlu_sample_qa_100_42.jsonl"
OUT_DIR="output/scores"
OLLAMA_URL="http://localhost:11434"
LIMIT=100
RUNS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET_PATH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --models|--runs)
      IFS=',' read -ra items <<< "$2"
      for item in "${items[@]}"; do
        item="${item#"${item%%[![:space:]]*}"}"
        item="${item%"${item##*[![:space:]]}"}"
        [[ -n "$item" ]] && RUNS+=("$item")
      done
      shift 2
      ;;
    --url) OLLAMA_URL="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

[[ ${#RUNS[@]} -eq 0 ]] && RUNS=("gemma3:4b")
[[ -s "$DATASET_PATH" ]] || { echo "Dataset missing or empty: $DATASET_PATH" >&2; exit 1; }
curl -fsS "${OLLAMA_URL%/}/api/tags" >/dev/null || { echo "Ollama not reachable at $OLLAMA_URL" >&2; exit 1; }

mkdir -p "$OUT_DIR"
SCOREBOARD_FILE="${OUT_DIR}/scoreboard.jsonl"

for entry in "${RUNS[@]}"; do
  last="${entry##*:}"
  low="$(printf '%s' "$last" | tr '[:upper:]' '[:lower:]')"
  if [[ "$low" == "true" || "$low" == "false" ]]; then
    model="${entry%:*}"
    thinking="$low"
    tag="$low"
  else
    model="$entry"
    thinking="default"
    tag="default"
  fi

  safe_model="${model//[:\/ ]/_}"
  log_file="${OUT_DIR}/${safe_model}_${tag}_results.jsonl"
  summary_file="${OUT_DIR}/${safe_model}_${tag}_summary.json"

  echo "Benchmarking ${model} (thinking=${thinking})..."
  cmd=(
    python scripts/benchmark_models.py
    --dataset "$DATASET_PATH"
    --model "$model"
    --url "$OLLAMA_URL"
    --limit "$LIMIT"
    --log-file "$log_file"
    --summary-file "$summary_file"
    --scoreboard-file "$SCOREBOARD_FILE"
  )
  [[ "$thinking" != "default" ]] && cmd+=(--thinking "$thinking")

  "${cmd[@]}"
  ollama stop "$model" >/dev/null 2>&1 || true
done