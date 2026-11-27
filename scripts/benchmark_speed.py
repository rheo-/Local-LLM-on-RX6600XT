import argparse
from html import parser
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
import hashlib
from datetime import datetime, timezone
from pathlib import Path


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
    accuracy_pct: float,
    correct_count: int,
    total_count: int,
    mean_tps: float,
    median_tps: float,
    mean_prompt_tps: float,
    log_path: Path,
    dataset_info: dict,
) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "accuracy_pct": round(accuracy_pct, 2),
        "correct": correct_count,
        "total": total_count,
        "mean_gen_tok_per_sec": round(mean_tps, 2),
        "median_gen_tok_per_sec": round(median_tps, 2),
        "mean_prompt_tok_per_sec": round(mean_prompt_tps, 2),
        "log_file": str(log_path),
        "dataset": dataset_info,
    }
    summary_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with scoreboard_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def post_generate(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    num_predict: int = 64,
    keep_alive: str = "10m",
    timeout: int = 120,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
    # Normalize full-width ASCII (e.g., Ａ -> A) and whitespace
    normalized = text.translate(str.maketrans(
        "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ０１２３４５６７８９",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    ))
    return re.sub(r"\s+", " ", normalized.strip())


def extract_prediction(raw_output: str, expected: str) -> str:
    cleaned = normalize_text(raw_output)
    exp_norm = normalize_text(expected)

    # If expected is a single choice letter like A/B/C/D, extract matching choice token
    if re.fullmatch(r"[A-Za-z]", exp_norm):
        match = re.search(r"\b([A-Da-d])\b", cleaned)
        if match:
            return match.group(1).upper()
        first_char = cleaned[:1].upper()
        return first_char

    # Otherwise compare normalized first line / full response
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
    parser.add_argument("--model", default="gemma3:4b", help="Ollama model tag (default: gemma3:4b)")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--limit", type=int, default=None, help="Max number of items to evaluate")
    parser.add_argument("--num-predict", type=int, default=64, help="Max tokens to generate per item")
    parser.add_argument("--log-file", default="output/benchmark_results.jsonl", help="Output log path")
    parser.add_argument("--summary-file", default=None, help="Optional per-model summary JSON path")
    parser.add_argument("--scoreboard-file", default=None, help="Optional append-only scoreboard JSONL path")
    args = parser.parse_args()

    items = load_dataset(args.dataset, limit=args.limit)
    if not items:
        raise SystemExit("Dataset is empty.")

    print(f"Model: {args.model} | Items: {len(items)} | Server: {args.url}")

    # Warm-up run so cold model load into VRAM does not skew benchmark metrics
    try:
        warmup_resp = post_generate(
            base_url=args.url,
            model=args.model,
            prompt="日本語で「了解」と一言だけ返してください。",
            temperature=0.0,
            num_predict=16,
        )
        print(f"Warm-up complete (eval_count={warmup_resp.get('eval_count', 0)}).")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to connect to Ollama at {args.url}: {exc}") from exc

    tps_values: List[float] = []
    prompt_tps_values: List[float] = []
    correct_count = 0

    with open(args.log_file, "w", encoding="utf-8") as log_f:
        for i, row in enumerate(items, start=1):
            prompt = row["prompt"]
            expected = str(row["answer"])

            t0 = time.perf_counter()
            resp = post_generate(
                base_url=args.url,
                model=args.model,
                prompt=prompt,
                temperature=0.0,
                num_predict=args.num_predict,
            )
            wall_s = time.perf_counter() - t0

            raw_text = resp.get("response", "")
            pred = extract_prediction(raw_text, expected)
            is_correct = score_prediction(pred, expected)
            if is_correct:
                correct_count += 1

            metrics = compute_metrics(resp, wall_s)
            if metrics["gen_tokens_per_sec"] is not None:
                tps_values.append(metrics["gen_tokens_per_sec"])
            if metrics["prompt_tokens_per_sec"] is not None:
                prompt_tps_values.append(metrics["prompt_tokens_per_sec"])

            record = {
                "index": i,
                "id": row["id"],
                "expected": expected,
                "prediction": pred,
                "correct": is_correct,
                "raw_response": raw_text,
                **metrics,
            }
            log_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            tps_str = f"{metrics['gen_tokens_per_sec']:.2f}" if metrics["gen_tokens_per_sec"] else "n/a"
            print(f"[{i}/{len(items)}] id={row['id']} correct={is_correct} gen_tps={tps_str} pred={pred!r}")

    accuracy = (correct_count / len(items)) * 100.0
    mean_tps = statistics.mean(tps_values) if tps_values else 0.0
    median_tps = statistics.median(tps_values) if tps_values else 0.0
    mean_prompt_tps = statistics.mean(prompt_tps_values) if prompt_tps_values else 0.0
    dataset_info = dataset_fingerprint(Path(args.dataset), len(items))

    summary_path = Path(args.summary_file) if args.summary_file else Path(args.log_file).with_suffix(".json")
    scoreboard_path = Path(args.scoreboard_file) if args.scoreboard_file else summary_path.parent / "scoreboard.jsonl"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    scoreboard_path.parent.mkdir(parents=True, exist_ok=True)

    save_score_records(
        summary_path=summary_path,
        scoreboard_path=scoreboard_path,
        model=args.model,
        accuracy_pct=accuracy,
        correct_count=correct_count,
        total_count=len(items),
        mean_tps=mean_tps,
        median_tps=median_tps,
        mean_prompt_tps=mean_prompt_tps,
        log_path=Path(args.log_file),
        dataset_info=dataset_info,
    )

    print("\n--- Summary ---")
    print(f"Accuracy:             {correct_count}/{len(items)} ({accuracy:.2f}%)")
    print(f"Mean gen tok/s:       {mean_tps:.2f}")
    print(f"Median gen tok/s:     {median_tps:.2f}")
    print(f"Mean prompt tok/s:    {mean_prompt_tps:.2f}")
    print(f"Detailed log saved to: {args.log_file}")


if __name__ == "__main__":
    main()