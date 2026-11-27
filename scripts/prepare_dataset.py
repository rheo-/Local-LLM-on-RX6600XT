import argparse
import csv
import json
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional


CHOICE_KEYS = [
    ["Choice A", "Choice B", "Choice C", "Choice D"],
    ["選択肢A", "選択肢B", "選択肢C", "選択肢D"],
    ["A", "B", "C", "D"],
]
QUESTION_KEYS = ["Question", "question", "問題"]
ANSWER_KEYS = ["Answer", "answer", "正解"]
LETTERS = ["A", "B", "C", "D"]
ENCODINGS = ("utf-8-sig", "cp932", "latin-1")

def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    last_err: Optional[Exception] = None
    for enc in ENCODINGS:
        try:
            with csv_path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError as exc:
            last_err = exc
    raise UnicodeDecodeError(
        last_err.encoding if last_err else "utf-8",
        last_err.object if last_err else b"",
        last_err.start if last_err else 0,
        last_err.end if last_err else 1,
        f"Failed to decode {csv_path} with encodings {ENCODINGS}",
    )

def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def pick_column(row: Dict[str, str], candidates: List[str]) -> Optional[str]:
    stripped = {k.strip(): v for k, v in row.items() if k is not None}
    for key in candidates:
        if key in stripped and stripped[key] is not None and str(stripped[key]).strip() != "":
            return str(stripped[key]).strip()
    return None


def pick_choices(row: Dict[str, str]) -> Optional[List[str]]:
    stripped = {k.strip(): v for k, v in row.items() if k is not None}
    for group in CHOICE_KEYS:
        if all(col in stripped and stripped[col] is not None for col in group):
            return [str(stripped[col]).strip() for col in group]
    return None


def normalize_answer(raw_ans: str, choices: List[str]) -> Optional[str]:
    ans = raw_ans.strip().upper()
    if ans in LETTERS:
        return ans
    if ans in {"0", "1", "2", "3"}:
        return LETTERS[int(ans)]
    if ans in {"1", "2", "3", "4"}:
        return LETTERS[int(ans) - 1]
    for letter, text in zip(LETTERS, choices):
        if raw_ans.strip() == text:
            return letter
    return None


def build_items(extract_dir: Path) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    csv_files = sorted(extract_dir.rglob("*.csv"))

    for csv_path in csv_files:
        subject = csv_path.stem
        rows = read_csv_rows(csv_path)
        for idx, row in enumerate(rows, start=1):
            question = pick_column(row, QUESTION_KEYS)
            choices = pick_choices(row)
            raw_ans = pick_column(row, ANSWER_KEYS)
            if not question or not choices or not raw_ans:
                continue

            ans_letter = normalize_answer(raw_ans, choices)
            if not ans_letter:
                continue

            choice_block = "\n".join(
                f"{letter}: {text}" for letter, text in zip(LETTERS, choices)
            )
            prompt = (
                f"次の質問に最も適切な選択肢を1つ選び、記号（A, B, C, D）だけで答えてください。\n"
                f"質問：{question}\n"
                f"{choice_block}\n"
                f"回答："
            )
            items.append(
                {
                    "id": f"{subject}_{idx}",
                    "subject": subject,
                    "prompt": prompt,
                    "answer": ans_letter,
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Unzip JMMLU.zip and build a sample JSONL.")
    parser.add_argument("--zip-path", required=True, help="Path to JMMLU.zip")
    parser.add_argument("--extract-dir", default="data/jmmlu_raw/extracted", help="Folder to unpack zip into")
    parser.add_argument("--output", default="data/jmmlu_sample_qa.jsonl", help="Output JSONL path")
    parser.add_argument("--limit", type=int, default=100, help="Number of sample items to write")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    extract_dir = Path(args.extract_dir)
    out_path = Path(args.output)

    extract_zip(zip_path, extract_dir)
    items = build_items(extract_dir)
    if not items:
        raise SystemExit(f"No valid CSV items found under {extract_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(items)
    sample = items[: args.limit]

    with out_path.open("w", encoding="utf-8") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Extracted to {extract_dir} | Found {len(items)} items | Wrote {len(sample)} to {out_path}")


if __name__ == "__main__":
    main()