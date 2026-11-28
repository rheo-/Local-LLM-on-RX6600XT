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
) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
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
    summary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with scoreboard_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate(
    base_url: str,
    model: str,
    prompt: str,
    think: Optional[bool] = None,
    temperature: float = 0.0,
    num_predict: int = 64,
    keep_alive: str = "10m",
    timeout: int = 1200,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/generate"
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
    if think is not None:
        payload["think"] = think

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


def compute_metrics(api_resp: Dict[str, Any], wall_seconds: float) -> Dict[str, Optional[float]]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ollama model speed and accuracy.")
    parser.add_argument("--dataset", required=True, help="Path to JSONL benchmark file")
    parser.add_argument("--model", default="gemma3:4b", help="Ollama model tag")
    parser.add_argument("--thinking", default=None, help="Enable thinking mode (True/False) or leave unset for default")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--limit", type=int, default=None, help="Max number of items to evaluate")
    parser.add_argument("--num-predict", type=int, default=None, help="Max tokens to generate per item")
    parser.add_argument("--log-file", default="output/scores/benchmark_results.jsonl", help="Output log path")
    parser.add_argument("--summary-file", default=None, help="Optional per-model summary JSON path")
    parser.add_argument("--scoreboard-file", default=None, help="Optional append-only scoreboard JSONL path")
    args = parser.parse_args()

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
        f"Model: {args.model} | think={think_flag} | num_predict={num_predict} "
        f"| Items: {len(items)} | Server: {args.url}"
    )

    try:
        warmup_resp = generate(
            base_url=args.url,
            model=args.model,
            prompt="日本語で「了解」と一言だけ返してください。",
            temperature=0.0,
            num_predict=16,
            think=False,
        )
        print(f"Warm-up complete (eval_count={warmup_resp.get('eval_count', 0)}).")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to connect to Ollama at {args.url}: {exc}") from exc

    tps_list: List[float] = []
    prompt_tps_list: List[float] = []
    vram_list: List[float] = []
    correct_count = 0
    total_wall = 0.0

    with log_path.open("w", encoding="utf-8") as log_f, vram_log_path.open("w", encoding="utf-8") as vram_f:
        for i, row in enumerate(items, start=1):
            prompt = row["prompt"]
            expected = str(row["answer"])

            t0 = time.perf_counter()
            resp = generate(
                base_url=args.url,
                model=args.model,
                prompt=prompt,
                think=think_flag,
                temperature=0.0,
                num_predict=num_predict,
            )
            wall_s = time.perf_counter() - t0
            total_wall += wall_s

            answer_text = resp.get("response") or ""
            thinking_text = resp.get("thinking") or ""
            pred = extract_prediction(answer_text, expected)
            is_correct = score_prediction(pred, expected)
            if is_correct:
                correct_count += 1

            metrics = compute_metrics(resp, wall_s)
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
                "model": args.model,
                "think": think_flag,
                **(vram_info or {"vram_used_mb": None}),
            }
            vram_f.write(json.dumps(vram_entry, ensure_ascii=False) + "\n")

            record = {
                "index": i,
                "id": row["id"],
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

            tps_str = f"{metrics['gen_tokens_per_sec']:.2f}" if metrics["gen_tokens_per_sec"] else "n/a"
            print(f"[{i}/{len(items)}] id={row['id']} correct={is_correct} gen_tps={tps_str} pred={pred!r}")

    accuracy_pct = (correct_count / len(items)) * 100.0
    mean_tps = statistics.mean(tps_list) if tps_list else 0.0
    median_tps = statistics.median(tps_list) if tps_list else 0.0
    mean_prompt_tps = statistics.mean(prompt_tps_list) if prompt_tps_list else 0.0
    median_prompt_tps = statistics.median(prompt_tps_list) if prompt_tps_list else 0.0
    peak_vram_mb = max(vram_list) if vram_list else None

    dataset_info = dataset_fingerprint(Path(args.dataset), len(items))
    save_score_records(
        summary_path=summary_path,
        scoreboard_path=scoreboard_path,
        model=args.model,
        think=think_flag,
        num_predict=num_predict,
        accuracy_pct=accuracy_pct,
        correct_count=correct_count,
        total_count=len(items),
        mean_tps=mean_tps,
        median_tps=median_tps,
        mean_prompt_tps=mean_prompt_tps,
        median_prompt_tps=median_prompt_tps,
        total_wall_seconds=total_wall,
        peak_vram_mb=peak_vram_mb,
        log_path=log_path,
        vram_log_path=vram_log_path,
        dataset_info=dataset_info,
    )

    print(
        f"Done | Acc: {accuracy_pct:.2f}% ({correct_count}/{len(items)}) | "
        f"Mean gen tok/s: {mean_tps:.2f} | Peak VRAM: {peak_vram_mb} MB"
    )


if __name__ == "__main__":
    main()