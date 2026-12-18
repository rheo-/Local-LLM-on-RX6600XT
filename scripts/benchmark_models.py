import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


def _read_sysfs_vram_mb() -> Optional[Dict[str, float]]:
    used_paths = sorted(glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_used"))
    total_paths = sorted(glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total"))
    if not used_paths or not total_paths:
        return None
    try:
        used_bytes = sum(int(Path(p).read_text().strip()) for p in used_paths)
        total_bytes = sum(int(Path(p).read_text().strip()) for p in total_paths)
        if total_bytes <= 0:
            return None
        used_mb = used_bytes / (1024 * 1024)
        total_mb = total_bytes / (1024 * 1024)
        return {
            "vram_used_mb": round(used_mb, 1),
            "vram_total_mb": round(total_mb, 1),
            "vram_used_pct": round((used_mb / total_mb) * 100.0, 2),
            "vram_source": "sysfs",
        }  # type: ignore
    except Exception:
        return None


def _extract_mb_pairs(obj: Any, pairs: List[Tuple[float, Optional[float]]]) -> None:
    if isinstance(obj, dict):
        used_keys = ("VRAM Total Used Memory (B)", "vram_used_bytes", "used_vram_bytes")
        total_keys = ("VRAM Total Memory (B)", "vram_total_bytes", "total_vram_bytes")
        used_b = next((obj[k] for k in used_keys if isinstance(obj.get(k), (int, float))), None)
        total_b = next((obj[k] for k in total_keys if isinstance(obj.get(k), (int, float))), None)
        if used_b is not None:
            pairs.append((float(used_b) / (1024 * 1024), float(total_b) / (1024 * 1024) if total_b else None))
        for v in obj.values():
            _extract_mb_pairs(v, pairs)
    elif isinstance(obj, list):
        for item in obj:
            _extract_mb_pairs(item, pairs)


def get_amd_vram_usage() -> Optional[Dict[str, Any]]:
    # 1. Try amd-smi JSON output
    try:
        proc = subprocess.run(
            ["amd-smi", "metric", "--mem", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            pairs: List[Tuple[float, Optional[float]]] = []
            _extract_mb_pairs(data, pairs)
            if pairs:
                used_mb = sum(u for u, _ in pairs)
                totals = [t for _, t in pairs if t and t > 0]
                total_mb = sum(totals) if len(totals) == len(pairs) else None
                return {
                    "vram_used_mb": round(used_mb, 1),
                    "vram_total_mb": round(total_mb, 1) if total_mb else None,
                    "vram_used_pct": round((used_mb / total_mb) * 100.0, 2) if total_mb else None,
                    "vram_source": "amd-smi",
                }
    except Exception:
        pass

    # 2. Try rocm-smi JSON output
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            pairs = []
            _extract_mb_pairs(data, pairs)
            if pairs:
                used_mb = sum(u for u, _ in pairs)
                totals = [t for _, t in pairs if t and t > 0]
                total_mb = sum(totals) if len(totals) == len(pairs) else None
                return {
                    "vram_used_mb": round(used_mb, 1),
                    "vram_total_mb": round(total_mb, 1) if total_mb else None,
                    "vram_used_pct": round((used_mb / total_mb) * 100.0, 2) if total_mb else None,
                    "vram_source": "rocm-smi",
                }
    except Exception:
        pass

    # 3. Fallback to Linux sysfs
    return _read_sysfs_vram_mb()


def parse_bool_arg(val: Optional[str]) -> Optional[bool]:
    if val is None:
        return None
    low = val.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    return None


def dataset_fingerprint(dataset_path: Path, item_count: int) -> dict:
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    return {
        "dataset_path": str(dataset_path),
        "dataset_sha256": digest,
        "item_count": item_count,
    }


def normalize_backend(backend: str) -> str:
    low = backend.strip().lower()
    if low == "ollama":
        return "ollama"
    if low in {"llama.cpp", "llamacpp", "llama_cpp", "llama-server"}:
        return "llama.cpp"
    raise ValueError(f"Unsupported backend: {backend!r}. Expected 'ollama' or 'llama.cpp'.")


def split_thinking_tags(text: str) -> Tuple[str, str]:
    """Separate <think>...</think> reasoning blocks from visible answer text."""
    thinking_parts: List[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thinking_parts.append(inner)
        return ""

    remaining = re.sub(r"<think>(.*?)</think>", _collect, text, flags=re.DOTALL)
    if "<think>" in remaining:
        before, after = remaining.split("<think>", 1)
        if after.strip():
            thinking_parts.append(after.strip())
        remaining = before

    return remaining.strip(), "\n".join(thinking_parts).strip()


def save_score_records(
    summary_path: Path,
    scoreboard_path: Path,
    model: str,
    think: Optional[bool],
    num_predict: int,
    accuracy_pct: float,
    correct_count: int,
    total_count: int,
    mean_tps: float,
    median_tps: float,
    mean_prompt_tps: float,
    median_prompt_tps: float,
    total_wall_seconds: float,
    peak_vram_mb: Optional[float],
    log_path: Path,
    vram_log_path: Path,
    dataset_info: dict,
    backend: str = "ollama",
    backend_version: Optional[str] = None,
    model_digest: Optional[str] = None,
    ctx_size: Optional[int] = None,
    gguf_sha256: Optional[str] = None,
) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "model": model,
        "think": think,
        "num_predict": num_predict,
        "accuracy_pct": round(accuracy_pct, 2),
        "correct": correct_count,
        "total": total_count,
        "mean_gen_tok_per_sec": round(mean_tps, 2),
        "median_gen_tok_per_sec": round(median_tps, 2),
        "mean_prompt_tok_per_sec": round(mean_prompt_tps, 2),
        "median_prompt_tok_per_sec": round(median_prompt_tps, 2),
        "total_wall_seconds": round(total_wall_seconds, 2),
        "peak_vram_mb": peak_vram_mb,
        "log_file": str(log_path),
        "vram_log_file": str(vram_log_path),
        "dataset": dataset_info,
    }
    for key, value in (
        ("backend_version", backend_version),
        ("model_digest", model_digest),
        ("ctx_size", ctx_size),
        ("gguf_sha256", gguf_sha256),
    ):
        if value is not None:
            record[key] = value
    summary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with scoreboard_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def fetch_ollama_model_digest(base_url: str, model: str) -> Optional[str]:
    """Best-effort Ollama model digest; None on any failure.

    Tries /api/show first (older servers embed "digest"), then falls back
    to /api/tags, whose per-model entries carry the digest (Ollama 0.40's
    /api/show no longer includes it).
    """
    base = base_url.rstrip("/")
    try:
        body = json.dumps({"name": model}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/show",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        digest = info.get("digest")
        if isinstance(digest, str) and digest:
            return digest
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"{base}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for entry in data.get("models", []):
            if isinstance(entry, dict) and entry.get("name") == model:
                digest = entry.get("digest")
                return digest if isinstance(digest, str) and digest else None
    except Exception:
        return None
    return None


def generate(
    base_url: str,
    model: str,
    prompt: str,
    think: Optional[bool] = None,
    temperature: float = 0.0,
    num_predict: int = 64,
    keep_alive: str = "10m",
    timeout: int = 1200,
    backend: str = "ollama",
    llama_api: str = "chat",
    num_ctx: Optional[int] = None,
) -> Dict[str, Any]:
    backend = normalize_backend(backend)
    base = base_url.rstrip("/")

    if backend == "ollama":
        url = f"{base}/api/generate"
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if num_ctx is not None:
            payload["options"]["num_ctx"] = num_ctx
        if think is not None:
            payload["think"] = think
    elif llama_api == "completion":
        url = f"{base}/completion"
        payload = {
            "prompt": prompt,
            "n_predict": num_predict,
            "temperature": temperature,
            "stream": False,
            "cache_prompt": False,
        }
    else:
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": num_predict,
            "stream": False,
            "cache_prompt": False,
        }
        if think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": think}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result: Dict[str, Any] = json.loads(resp.read().decode("utf-8"))

    return result


def extract_texts(
    api_resp: Dict[str, Any],
    backend: str = "ollama",
    llama_api: str = "chat",
) -> Tuple[str, str]:
    if backend == "ollama":
        return (api_resp.get("response") or "", api_resp.get("thinking") or "")

    if llama_api == "completion" or ("content" in api_resp and "choices" not in api_resp):
        return split_thinking_tags(api_resp.get("content") or "")

    choices = api_resp.get("choices") or []
    msg = choices[0].get("message") or {} if choices else {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if reasoning:
        return content.strip(), reasoning.strip()
    return split_thinking_tags(content)


def compute_metrics(
    api_resp: Dict[str, Any],
    wall_seconds: float,
    backend: str = "ollama",
) -> Dict[str, Optional[float]]:
    if backend == "llama.cpp":
        timings = api_resp.get("timings") or {}
        usage = api_resp.get("usage") or {}
        eval_count = timings.get("predicted_n")
        if eval_count is None:
            eval_count = usage.get("completion_tokens") or 0
        predicted_ms = timings.get("predicted_ms") or 0.0

        prompt_eval_count = timings.get("prompt_n")
        if prompt_eval_count is None:
            prompt_eval_count = usage.get("prompt_tokens") or 0
        prompt_ms = timings.get("prompt_ms") or 0.0

        gen_seconds = (predicted_ms / 1000.0) if predicted_ms > 0 else None
        gen_tps = (eval_count / gen_seconds) if gen_seconds else timings.get("predicted_per_second")
        prompt_tps = (
            (prompt_eval_count / (prompt_ms / 1000.0))
            if prompt_ms > 0
            else timings.get("prompt_per_second")
        )
        return {
            "eval_count": eval_count,
            "gen_seconds": gen_seconds,
            "gen_tokens_per_sec": gen_tps,
            "prompt_eval_count": prompt_eval_count,
            "prompt_tokens_per_sec": prompt_tps,
            "wall_seconds": wall_seconds,
        }

    eval_count = api_resp.get("eval_count") or 0
    eval_duration_ns = api_resp.get("eval_duration") or 0
    prompt_eval_count = api_resp.get("prompt_eval_count") or 0
    prompt_eval_duration_ns = api_resp.get("prompt_eval_duration") or 0

    gen_tps = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else None
    prompt_tps = (
        (prompt_eval_count / (prompt_eval_duration_ns / 1e9))
        if prompt_eval_duration_ns > 0
        else None
    )
    gen_seconds = eval_duration_ns / 1e9 if eval_duration_ns > 0 else None

    return {
        "eval_count": eval_count,
        "gen_seconds": gen_seconds,
        "gen_tokens_per_sec": gen_tps,
        "prompt_eval_count": prompt_eval_count,
        "prompt_tokens_per_sec": prompt_tps,
        "wall_seconds": wall_seconds,
    }


def normalize_text(text: str) -> str:
    normalized = text.translate(str.maketrans(
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ０１２３４５６７８９",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    ))
    return re.sub(r"\s+", " ", normalized.strip())


def extract_prediction(raw_output: str, expected: str) -> str:
    cleaned = normalize_text(raw_output)
    exp_norm = normalize_text(expected)

    if re.fullmatch(r"[A-Za-z]", exp_norm):
        match = re.search(r"\b([A-Da-d])\b", cleaned)
        if match:
            return match.group(1).upper()
        first_char = cleaned[:1].upper()
        return first_char

    first_line = cleaned.split("\n")[0].strip()
    return first_line if exp_norm in cleaned and len(exp_norm) <= 20 else cleaned


def score_prediction(prediction: str, expected: str) -> bool:
    pred_norm = normalize_text(prediction).lower()
    exp_norm = normalize_text(expected).lower()
    if not exp_norm:
        return False
    if re.fullmatch(r"[a-z0-9]", exp_norm):
        return pred_norm == exp_norm
    return pred_norm == exp_norm or exp_norm in pred_norm


def load_dataset(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item.setdefault("id", str(idx))
            rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    """Read parseable dict rows from a JSONL file; never raises on corrupt lines."""
    rows: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def completed_item_ids(log_path: Path) -> set[str]:
    """Item ids already present in a (possibly truncated) results log."""
    return {str(row["id"]) for row in _read_jsonl_rows(log_path) if "id" in row}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local LLM speed and accuracy (Ollama or llama.cpp).")
    parser.add_argument("--dataset", required=True, help="Path to JSONL benchmark file")
    parser.add_argument("--backend", default="ollama", help="Inference backend: ollama or llama.cpp")
    parser.add_argument("--model", default="gemma3:4b", help="Model tag or identifier")
    parser.add_argument("--thinking", default=None, help="Enable thinking mode (True/False) or leave unset for default")
    parser.add_argument("--url", default=None, help="Server URL (default: http://localhost:11434 for ollama, http://localhost:8080 for llama.cpp)")
    parser.add_argument("--llama-api", choices=["chat", "completion"], default="chat", help="llama-server API endpoint style")
    parser.add_argument("--limit", type=int, default=None, help="Max number of items to evaluate")
    parser.add_argument("--num-predict", type=int, default=None, help="Max tokens to generate per item")
    parser.add_argument("--log-file", default="output/scores/benchmark_results.jsonl", help="Output log path")
    parser.add_argument("--summary-file", default=None, help="Optional per-model summary JSON path")
    parser.add_argument("--scoreboard-file", default=None, help="Optional append-only scoreboard JSONL path")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run: append to the existing log file, skip items already present in it, and recompute the summary (including total_wall_seconds from each row's wall_seconds) over the merged log")
    parser.add_argument("--num-ctx", type=int, default=None, help="Ollama context size (options.num_ctx); ignored by llama.cpp")
    parser.add_argument("--ctx-size", type=int, default=None, help="Context size recorded in the summary (defaults to --num-ctx)")
    parser.add_argument("--backend-version", default=None, help="Backend version string recorded in the summary (best-effort, supplied by run_benchmark.sh)")
    parser.add_argument("--gguf-sha256", default=None, help="SHA-256 of the local GGUF file recorded in the summary (llama.cpp runs)")
    args = parser.parse_args()

    backend = normalize_backend(args.backend)
    server_url = args.url or ("http://localhost:11434" if backend == "ollama" else "http://localhost:8080")

    think_flag = parse_bool_arg(args.thinking)
    if args.num_predict is not None:
        num_predict = args.num_predict
    else:
        num_predict = 4096 if think_flag is True else 64

    items = load_dataset(args.dataset, limit=args.limit)
    if not items:
        raise SystemExit("Dataset is empty.")

    log_path = Path(args.log_file)
    summary_path = Path(args.summary_file) if args.summary_file else log_path.with_suffix(".json")
    scoreboard_path = Path(args.scoreboard_file) if args.scoreboard_file else log_path.parent / "scoreboard.jsonl"
    vram_log_path = log_path.with_name(f"{log_path.stem}_vram.jsonl")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    scoreboard_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Backend: {backend} | Model: {args.model} | think={think_flag} | num_predict={num_predict} "
        f"| Items: {len(items)} | Server: {server_url}"
    )

    try:
        warmup_resp = generate(
            base_url=server_url,
            model=args.model,
            prompt="日本語で「了解」と一言だけ返してください。",
            temperature=0.0,
            num_predict=16,
            think=False,
            backend=backend,
            llama_api=args.llama_api,
            num_ctx=args.num_ctx,
        )
        warmup_metrics = compute_metrics(warmup_resp, 0.0, backend=backend)
        print(f"Warm-up complete (eval_count={warmup_metrics['eval_count']}).")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP error from {backend} at {server_url}: {exc} | {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to connect to {backend} at {server_url}: {exc}") from exc

    tps_list: List[float] = []
    prompt_tps_list: List[float] = []
    vram_list: List[float] = []
    correct_count = 0
    total_wall = 0.0

    completed_ids = completed_item_ids(log_path) if args.resume else set()
    open_mode = "a" if args.resume else "w"
    if args.resume and completed_ids:
        already = sum(1 for row in items if str(row.get("id")) in completed_ids)
        print(f"Resume: {already}/{len(items)} items already completed, will skip")

    with log_path.open(open_mode, encoding="utf-8") as log_f, vram_log_path.open(open_mode, encoding="utf-8") as vram_f:
        for i, row in enumerate(items, start=1):
            if args.resume and str(row.get("id")) in completed_ids:
                print(f"[{i}/{len(items)}] id={row['id']} skipped (already completed)")
                continue
            prompt = row["prompt"]
            expected = str(row["answer"])

            t0 = time.perf_counter()
            resp = generate(
                base_url=server_url,
                model=args.model,
                prompt=prompt,
                think=think_flag,
                temperature=0.0,
                num_predict=num_predict,
                backend=backend,
                llama_api=args.llama_api,
                num_ctx=args.num_ctx,
            )
            wall_s = time.perf_counter() - t0
            total_wall += wall_s

            answer_text, thinking_text = extract_texts(resp, backend=backend, llama_api=args.llama_api)
            pred = extract_prediction(answer_text, expected)
            is_correct = score_prediction(pred, expected)
            if is_correct:
                correct_count += 1

            metrics = compute_metrics(resp, wall_s, backend=backend)
            if metrics["gen_tokens_per_sec"] is not None:
                tps_list.append(metrics["gen_tokens_per_sec"])
            if metrics["prompt_tokens_per_sec"] is not None:
                prompt_tps_list.append(metrics["prompt_tokens_per_sec"])

            vram_info = get_amd_vram_usage()
            vram_used = vram_info["vram_used_mb"] if vram_info else None
            if vram_used is not None:
                vram_list.append(vram_used)

            vram_entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "index": i,
                "id": row["id"],
                "backend": backend,
                "model": args.model,
                "think": think_flag,
                **(vram_info or {"vram_used_mb": None}),
            }
            vram_f.write(json.dumps(vram_entry, ensure_ascii=False) + "\n")

            record = {
                "index": i,
                "id": row["id"],
                "backend": backend,
                "model": args.model,
                "think": think_flag,
                "expected": expected,
                "prediction": pred,
                "correct": is_correct,
                "response": answer_text,
                "thinking": thinking_text,
                "vram_used_mb": vram_used,
                **metrics,
            }
            log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_f.flush()
            vram_f.flush()

            tps_str = f"{metrics['gen_tokens_per_sec']:.2f}" if metrics["gen_tokens_per_sec"] else "n/a"
            print(f"[{i}/{len(items)}] id={row['id']} correct={is_correct} gen_tps={tps_str} pred={pred!r}")

    total_count = len(items)
    if args.resume:
        merged_rows = _read_jsonl_rows(log_path)
        if merged_rows:
            total_count = len(merged_rows)
            correct_count = sum(1 for r in merged_rows if r.get("correct") is True)
            tps_list = [
                float(r["gen_tokens_per_sec"])
                for r in merged_rows
                if isinstance(r.get("gen_tokens_per_sec"), (int, float))
            ]
            prompt_tps_list = [
                float(r["prompt_tokens_per_sec"])
                for r in merged_rows
                if isinstance(r.get("prompt_tokens_per_sec"), (int, float))
            ]
            total_wall = sum(
                float(r["wall_seconds"])
                for r in merged_rows
                if isinstance(r.get("wall_seconds"), (int, float))
            )
            merged_vram = [
                float(r["vram_used_mb"])
                for r in _read_jsonl_rows(vram_log_path)
                if isinstance(r.get("vram_used_mb"), (int, float))
            ]
            if merged_vram:
                vram_list = merged_vram

    accuracy_pct = (correct_count / total_count) * 100.0 if total_count else 0.0
    mean_tps = statistics.mean(tps_list) if tps_list else 0.0
    median_tps = statistics.median(tps_list) if tps_list else 0.0
    mean_prompt_tps = statistics.mean(prompt_tps_list) if prompt_tps_list else 0.0
    median_prompt_tps = statistics.median(prompt_tps_list) if prompt_tps_list else 0.0
    peak_vram_mb = max(vram_list) if vram_list else None

    dataset_info = dataset_fingerprint(Path(args.dataset), total_count)
    run_ctx_size = args.ctx_size if args.ctx_size is not None else args.num_ctx
    model_digest = (
        fetch_ollama_model_digest(server_url, args.model) if backend == "ollama" else None
    )
    save_score_records(
        summary_path=summary_path,
        scoreboard_path=scoreboard_path,
        model=args.model,
        think=think_flag,
        num_predict=num_predict,
        accuracy_pct=accuracy_pct,
        correct_count=correct_count,
        total_count=total_count,
        mean_tps=mean_tps,
        median_tps=median_tps,
        mean_prompt_tps=mean_prompt_tps,
        median_prompt_tps=median_prompt_tps,
        total_wall_seconds=total_wall,
        peak_vram_mb=peak_vram_mb,
        log_path=log_path,
        vram_log_path=vram_log_path,
        dataset_info=dataset_info,
        backend=backend,
        backend_version=args.backend_version,
        model_digest=model_digest,
        ctx_size=run_ctx_size,
        gguf_sha256=args.gguf_sha256,
    )

    print(
        f"Done | Acc: {accuracy_pct:.2f}% ({correct_count}/{total_count}) | "
        f"Mean gen tok/s: {mean_tps:.2f} | Peak VRAM: {peak_vram_mb} MB"
    )


if __name__ == "__main__":
    main()