import argparse
import json
from pathlib import Path


def load_rows(scoreboard_path: Path) -> list[dict]:
    rows = []
    with scoreboard_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def backend_of(row: dict) -> str:
    return str(row.get("backend") or "ollama")


def deduplicate(rows: list[dict]) -> list[dict]:
    # Latest row per (model, backend, think) — same key as
    # generate_plots.deduplicate_entries.
    latest: dict[tuple, dict] = {}
    for row in rows:
        key = (row.get("model"), backend_of(row), str(row.get("think")))
        latest[key] = row
    return list(latest.values())


def sort_rows(rows: list[dict]) -> list[dict]:
    first_seen: dict[str, int] = {}
    for idx, row in enumerate(rows):
        model = str(row.get("model", "unknown"))
        if model not in first_seen:
            first_seen[model] = idx
    think_order = {False: 0, None: 1, True: 2}
    backend_order = {"ollama": 0, "llama.cpp": 1}
    return sorted(
        rows,
        key=lambda r: (
            first_seen[str(r.get("model", "unknown"))],
            backend_order.get(backend_of(r), 2),
            think_order.get(r.get("think"), 1),
        ),
    )


def think_label(think) -> str:
    if think is True:
        return "ON"
    if think is False:
        return "OFF"
    return "default"


def fmt(value, decimals: int) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{value:.{decimals}f}"


def render_table(rows: list[dict]) -> str:
    lines = [
        "| Model | Backend | Think | Accuracy % | Gen tok/s | Prompt tok/s | Wall s | Peak VRAM MB | n |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sort_rows(deduplicate(rows)):
        lines.append(
            "| {model} | {backend} | {think} | {acc} | {gen} | {prompt} | {wall} | {vram} | {n} |".format(
                model=row.get("model", "unknown"),
                backend=backend_of(row),
                think=think_label(row.get("think")),
                acc=fmt(row.get("accuracy_pct"), 1),
                gen=fmt(row.get("mean_gen_tok_per_sec"), 1),
                prompt=fmt(row.get("mean_prompt_tok_per_sec"), 0),
                wall=fmt(row.get("total_wall_seconds"), 1),
                vram=fmt(row.get("peak_vram_mb"), 0),
                n=row.get("total", "-"),
            )
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render scoreboard.jsonl as a markdown results table.")
    parser.add_argument("--scoreboard", default="output/scores/scoreboard.jsonl")
    args = parser.parse_args()

    scoreboard_path = Path(args.scoreboard)
    if not scoreboard_path.is_file():
        print(f"Scoreboard not found: {scoreboard_path}")
        return 1
    print(render_table(load_rows(scoreboard_path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
