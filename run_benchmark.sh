#!/usr/bin/env bash
set -euo pipefail

# RX 6600 XT (gfx1032) is not in ROCm's default target list; the HIP build
# of llama-server targets gfx1030 and segfaults at graph init without this
# override. (The Ollama systemd service sets it separately.)
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"

DATASET_PATH="data/jmmlu_sample_qa_100_42.jsonl"
OUT_DIR="output/scores"
BACKEND="ollama"
SERVER_URL=""
LIMIT=100
NUM_PREDICT=""
NUM_CTX="4096"
RESUME=0
RUNS=()

LLAMA_CONFIG=""
LLAMA_SERVER_BIN="llama-server"
LLAMA_NGL="99"
LLAMA_CTX="8192"
LLAMA_REASONING_FORMAT="deepseek"
LLAMA_API="chat"
NO_SERVER_MANAGE=0

LLAMA_PID=""

usage() {
  cat <<'EOF'
Usage: bash run_benchmark.sh [OPTIONS]

Options:
  --backend NAME              ollama (default) or llama.cpp
  --dataset PATH              Dataset JSONL path (default: data/jmmlu_sample_qa_100_42.jsonl)
  --out-dir DIR               Output directory (default: output/scores)
  --models, --runs LIST       Comma-separated list of model[:true|false]
  --url URL                   Server URL (default: http://localhost:11434 for ollama, http://localhost:8080 for llama.cpp)
  --limit N                   Max items to evaluate (default: 100)
  --num-predict N             Override max generated tokens per item
  --num-ctx N                 Ollama context size (default: 4096; ignored by llama.cpp)
  --resume                    Resume interrupted runs: append to existing logs and skip completed items
  --llama-config PATH         JSON file mapping model names to GGUF paths & llama-server options
  --llama-server-bin PATH     Path/name of llama-server binary (default: llama-server)
  --llama-ngl N               GPU layers to offload for llama-server (default: 99)
  --llama-ctx N               Context size for llama-server (default: 8192)
  --llama-reasoning-format F  llama-server --reasoning-format (default: deepseek; 'none' to omit)
  --llama-api MODE            chat (default) or completion
  --no-server-manage          Do not start/stop llama-server; use already-running server at --url
  -h, --help                  Show this help
EOF
}

cleanup_llama_server() {
  if [[ -n "$LLAMA_PID" ]] && kill -0 "$LLAMA_PID" 2>/dev/null; then
    kill "$LLAMA_PID" 2>/dev/null || true
    for _ in {1..20}; do
      kill -0 "$LLAMA_PID" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "$LLAMA_PID" 2>/dev/null; then
      kill -9 "$LLAMA_PID" 2>/dev/null || true
    fi
    wait "$LLAMA_PID" 2>/dev/null || true
  fi
  LLAMA_PID=""
}

trap cleanup_llama_server EXIT INT TERM

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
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
    --url) SERVER_URL="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --num-predict) NUM_PREDICT="$2"; shift 2 ;;
    --num-ctx) NUM_CTX="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --llama-config) LLAMA_CONFIG="$2"; shift 2 ;;
    --llama-server-bin) LLAMA_SERVER_BIN="$2"; shift 2 ;;
    --llama-ngl) LLAMA_NGL="$2"; shift 2 ;;
    --llama-ctx) LLAMA_CTX="$2"; shift 2 ;;
    --llama-reasoning-format) LLAMA_REASONING_FORMAT="$2"; shift 2 ;;
    --llama-api) LLAMA_API="$2"; shift 2 ;;
    --no-server-manage) NO_SERVER_MANAGE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "$(printf '%s' "$BACKEND" | tr '[:upper:]' '[:lower:]')" in
  ollama) BACKEND="ollama" ;;
  llama.cpp|llamacpp|llama_cpp|llama-server) BACKEND="llama.cpp" ;;
  *) echo "Unsupported backend: $BACKEND (expected ollama or llama.cpp)" >&2; exit 1 ;;
esac

if [[ -z "$SERVER_URL" ]]; then
  if [[ "$BACKEND" == "ollama" ]]; then
    SERVER_URL="http://localhost:11434"
  else
    SERVER_URL="http://localhost:8080"
  fi
fi

[[ ${#RUNS[@]} -eq 0 ]] && RUNS=("gemma3:4b")
[[ -s "$DATASET_PATH" ]] || { echo "Dataset missing or empty: $DATASET_PATH" >&2; exit 1; }

http_ok() {
  python - "$1" <<'PY' >/dev/null 2>&1
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1], timeout=2) as resp:
    sys.exit(0 if 200 <= resp.status < 300 else 1)
PY
}

if [[ "$BACKEND" == "ollama" ]]; then
  http_ok "${SERVER_URL%/}/api/tags" || { echo "Ollama not reachable at $SERVER_URL" >&2; exit 1; }
elif [[ "$NO_SERVER_MANAGE" -eq 1 ]]; then
  http_ok "${SERVER_URL%/}/health" || { echo "llama-server not reachable at $SERVER_URL" >&2; exit 1; }
fi

if [[ -n "$LLAMA_CONFIG" && ! -f "$LLAMA_CONFIG" ]]; then
  echo "llama.cpp config file not found: $LLAMA_CONFIG" >&2
  exit 1
fi

parse_url_host_port() {
  python - "$1" <<'PY'
import sys
from urllib.parse import urlparse
u = urlparse(sys.argv[1])
host = u.hostname or "127.0.0.1"
port = u.port or (443 if u.scheme == "https" else 80)
print(host)
print(port)
PY
}

resolve_llama_entry() {
  local model_key="$1"
  python - "$LLAMA_CONFIG" "$model_key" "$LLAMA_NGL" "$LLAMA_CTX" "$LLAMA_REASONING_FORMAT" <<'PY'
import json
import sys
from pathlib import Path

cfg_path, model_key, default_ngl, default_ctx, default_rf = sys.argv[1:6]
entry = {}
if cfg_path:
    data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    if model_key in data:
        val = data[model_key]
        entry = {"model_path": val} if isinstance(val, str) else dict(val)

model_path = entry.get("model_path", "")
hf_spec = entry.get("hf", "")
if not model_path and not hf_spec and model_key.endswith(".gguf") and Path(model_key).is_file():
    model_path = model_key

print(model_path)
print(hf_spec)
print(str(entry.get("ngl", default_ngl)))
print(str(entry.get("ctx_size", default_ctx)))
print(str(entry.get("reasoning_format", default_rf)))
for arg in entry.get("extra_args", []):
    print(str(arg))
PY
}

start_llama_server() {
  local model_path="$1"
  local hf_spec="$2"
  local ngl="$3"
  local ctx_size="$4"
  local reasoning_fmt="$5"
  local log_path="$6"
  shift 6
  local extra_args=("$@")

  command -v "$LLAMA_SERVER_BIN" >/dev/null 2>&1 || {
    echo "llama-server binary not found: $LLAMA_SERVER_BIN" >&2
    exit 1
  }

  mapfile -t hp < <(parse_url_host_port "$SERVER_URL")
  local host="${hp[0]}"
  local port="${hp[1]}"

  local server_cmd=("$LLAMA_SERVER_BIN" --host "$host" --port "$port" -ngl "$ngl" -c "$ctx_size")
  if [[ -n "$model_path" ]]; then
    [[ -f "$model_path" ]] || { echo "GGUF model file not found: $model_path" >&2; exit 1; }
    server_cmd+=(-m "$model_path")
  elif [[ -n "$hf_spec" ]]; then
    server_cmd+=(-hf "$hf_spec")
  fi

  if [[ "$LLAMA_API" == "chat" ]]; then
    server_cmd+=(--jinja)
    if [[ -n "$reasoning_fmt" && "$reasoning_fmt" != "none" ]]; then
      server_cmd+=(--reasoning-format "$reasoning_fmt")
    fi
  fi

  if [[ ${#extra_args[@]} -gt 0 ]]; then
    server_cmd+=("${extra_args[@]}")
  fi

  echo "Starting llama-server (${server_cmd[*]})..."
  "${server_cmd[@]}" >"$log_path" 2>&1 &
  LLAMA_PID="$!"

  for _ in {1..240}; do
    if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
      echo "llama-server exited unexpectedly. Log tail ($log_path):" >&2
      tail -n 40 "$log_path" >&2 || true
      LLAMA_PID=""
      exit 1
    fi
    if http_ok "${SERVER_URL%/}/health"; then
      return 0
    fi
    sleep 0.5
  done

  echo "Timed out waiting for llama-server at ${SERVER_URL}/health. Log tail ($log_path):" >&2
  tail -n 40 "$log_path" >&2 || true
  cleanup_llama_server
  exit 1
}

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

  base_name="$model"
  if [[ "$base_name" == *.gguf ]]; then
    base_name="${base_name##*/}"
    base_name="${base_name%.gguf}"
  fi
  safe_model="${base_name//[:\/ ]/_}"

  if [[ "$BACKEND" == "ollama" ]]; then
    log_file="${OUT_DIR}/${safe_model}_${tag}_results.jsonl"
    summary_file="${OUT_DIR}/${safe_model}_${tag}_summary.json"
  else
    log_file="${OUT_DIR}/${safe_model}_llamacpp_${tag}_results.jsonl"
    summary_file="${OUT_DIR}/${safe_model}_llamacpp_${tag}_summary.json"
  fi

  managed_server=0
  m_path=""
  m_hf=""
  m_ctx=""
  if [[ "$BACKEND" == "llama.cpp" && "$NO_SERVER_MANAGE" -eq 0 ]]; then
    mapfile -t resolved < <(resolve_llama_entry "$model")
    m_path="${resolved[0]:-}"
    m_hf="${resolved[1]:-}"
    m_ngl="${resolved[2]:-$LLAMA_NGL}"
    m_ctx="${resolved[3]:-$LLAMA_CTX}"
    m_rf="${resolved[4]:-$LLAMA_REASONING_FORMAT}"
    m_extra=("${resolved[@]:5}")

    if [[ -n "$m_path" || -n "$m_hf" ]]; then
      server_log="${OUT_DIR}/${safe_model}_llamacpp_${tag}_server.log"
      start_llama_server "$m_path" "$m_hf" "$m_ngl" "$m_ctx" "$m_rf" "$server_log" "${m_extra[@]}"
      managed_server=1
    elif http_ok "${SERVER_URL%/}/health"; then
      echo "Using already-running llama-server at $SERVER_URL for ${model}"
    else
      echo "No GGUF mapping found for '$model' and no llama-server running at $SERVER_URL." >&2
      echo "Provide a .gguf path in --models, pass --llama-config, or start llama-server manually with --no-server-manage." >&2
      exit 1
    fi
  fi

  run_ctx_size="$NUM_CTX"
  backend_version_run=""
  gguf_sha256_run=""
  if [[ "$BACKEND" == "ollama" ]]; then
    backend_version_run="$(ollama --version 2>/dev/null | head -n 1 || true)"
  else
    run_ctx_size="${m_ctx:-$LLAMA_CTX}"
    if [[ "$managed_server" -eq 1 ]]; then
      backend_version_run="$("$LLAMA_SERVER_BIN" --version 2>/dev/null | head -n 1 || true)"
      if [[ -n "$m_path" && -f "$m_path" ]]; then
        gguf_sha256_run="$(sha256sum "$m_path" 2>/dev/null | awk '{print $1}' || true)"
      fi
    fi
  fi

  echo "Benchmarking ${model} [backend=${BACKEND}] (thinking=${thinking})..."
  cmd=(
    python scripts/benchmark_models.py
    --backend "$BACKEND"
    --dataset "$DATASET_PATH"
    --model "$model"
    --url "$SERVER_URL"
    --limit "$LIMIT"
    --log-file "$log_file"
    --summary-file "$summary_file"
    --scoreboard-file "$SCOREBOARD_FILE"
  )
  [[ "$BACKEND" == "llama.cpp" ]] && cmd+=(--llama-api "$LLAMA_API")
  [[ -n "$NUM_PREDICT" ]] && cmd+=(--num-predict "$NUM_PREDICT")
  [[ "$RESUME" -eq 1 ]] && cmd+=(--resume)
  cmd+=(--ctx-size "$run_ctx_size")
  if [[ "$BACKEND" == "ollama" && -n "$NUM_CTX" ]]; then cmd+=(--num-ctx "$NUM_CTX"); fi
  [[ -n "$backend_version_run" ]] && cmd+=(--backend-version "$backend_version_run")
  [[ -n "$gguf_sha256_run" ]] && cmd+=(--gguf-sha256 "$gguf_sha256_run")
  [[ "$thinking" != "default" ]] && cmd+=(--thinking "$thinking")

  "${cmd[@]}"

  if [[ "$BACKEND" == "ollama" ]]; then
    ollama stop "$model" >/dev/null 2>&1 || true
  elif [[ "$managed_server" -eq 1 ]]; then
    cleanup_llama_server
  fi
done
