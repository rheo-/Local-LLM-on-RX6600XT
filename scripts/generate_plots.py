import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import colorsys
from matplotlib import colors as mcolors


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def entry_backend(row: Dict[str, Any]) -> str:
    return str(row.get("backend") or "ollama")


def has_multiple_backends(rows: List[Dict[str, Any]]) -> bool:
    return len({entry_backend(r) for r in rows}) > 1


def run_label(row: Dict[str, Any], lang: str = "en", show_backend: bool = False) -> str:
    model = row.get("model", "unknown")
    think = row.get("think")
    backend = entry_backend(row)
    prefix = f"{model} [{backend}]" if (show_backend or backend != "ollama") else f"{model}"
    if lang == "ja":
        if think is True:
            return f"{prefix} (思考ON)"
        if think is False:
            return f"{prefix} (思考OFF)"
        return prefix
    if think is True:
        return f"{prefix} (think ON)"
    if think is False:
        return f"{prefix} (think OFF)"
    return prefix


PASTEL_COLORS = [
    "#A8D5BA",  # Soft sage green
    "#A7C7E7",  # Powder blue
    "#F3C69F",  # Soft peach apricot
    "#D7BDE2",  # Pale lilac
    "#F6E2A6",  # Warm butter cream
    "#B2DFDB",  # Pale aqua mist
]
PASTEL_EDGE = "#7B8D86"
PASTEL_TEXT = "#2F3E3B"
PASTEL_GRID = "#E2E8E5"
PASTEL_BG = "#FDFEFE"


def darken_pastel(hex_color: str, l_delta: float = -0.13, s_delta: float = 0.08) -> str:
    r, g, b = mcolors.to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l_new = max(0.0, min(1.0, l + l_delta))
    s_new = max(0.0, min(1.0, s + s_delta))
    r2, g2, b2 = colorsys.hls_to_rgb(h, l_new, s_new)
    return mcolors.to_hex((r2, g2, b2))


def build_run_colors(entries: List[Dict[str, Any]]) -> List[str]:
    model_to_base: Dict[str, str] = {}
    for row in entries:
        model = str(row.get("model", "unknown"))
        if model not in model_to_base:
            model_to_base[model] = PASTEL_COLORS[len(model_to_base) % len(PASTEL_COLORS)]

    run_colors: List[str] = []
    for row in entries:
        model = str(row.get("model", "unknown"))
        base = model_to_base[model]
        if row.get("think") is True:
            run_colors.append(darken_pastel(base))
        else:
            run_colors.append(base)
    return run_colors


def configure_font(plt: Any, lang: str) -> None:
    from matplotlib import font_manager

    jp_candidates = [
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAGothic",
        "TakaoPGothic",
        "VL PGothic",
        "Yu Gothic",
        "Meiryo",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_jp = next((name for name in jp_candidates if name in available), None)

    font_stack: List[str] = []
    if lang == "ja" and chosen_jp:
        font_stack.append(chosen_jp)
    font_stack.extend(["DejaVu Sans", "Arial"])
    if chosen_jp and chosen_jp not in font_stack:
        font_stack.append(chosen_jp)

    plt.rcParams["font.sans-serif"] = font_stack
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False


def apply_pastel_style(plt: Any, lang: str) -> None:
    configure_font(plt, lang)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8A96A8",
        "axes.linewidth": 0.8,
        "grid.color": PASTEL_GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
    })


def deduplicate_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest_by_key: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = (row.get("model"), entry_backend(row), str(row.get("think")))
        latest_by_key[key] = row
    return list(latest_by_key.values())


def sort_paired_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    entries = deduplicate_entries(rows)
    first_seen: Dict[str, int] = {}
    for idx, row in enumerate(entries):
        model = str(row.get("model", "unknown"))
        if model not in first_seen:
            first_seen[model] = idx

    think_order = {False: 0, None: 1, True: 2}
    backend_order = {"ollama": 0, "llama.cpp": 1}
    return sorted(
        entries,
        key=lambda r: (
            first_seen[str(r.get("model", "unknown"))],
            backend_order.get(entry_backend(r), 2),
            think_order.get(r.get("think"), 1),
        ),
    )


def plot_four_metrics_panel(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt

    apply_pastel_style(plt, lang)
    rows = load_jsonl(scoreboard_path)
    if not rows:
        print(f"No rows found in {scoreboard_path}")
        return

    entries = sort_paired_entries(rows)
    show_backend = has_multiple_backends(entries)
    labels = [run_label(r, lang=lang, show_backend=show_backend) for r in entries]
    acc = [float(r.get("accuracy_pct") or 0.0) for r in entries]
    gen_tps = [float(r.get("mean_gen_tok_per_sec") or 0.0) for r in entries]
    prompt_tps = [float(r.get("mean_prompt_tok_per_sec") or 0.0) for r in entries]
    wall_sec = [float(r.get("total_wall_seconds") or 0.0) for r in entries]

    colors = build_run_colors(entries)
    y = np.arange(len(labels))

    if lang == "ja":
        suptitle = "AMD RX6600XTでのローカルLLMの評価"
        panels = [
            (acc, "正解率 (%)", "高いほど良い", "{:.1f}%", (0, 105), False),
            (gen_tps, "平均 decode 速度 (tokens/sec)", "高いほど良い", "{:.1f}", None, False),
            (prompt_tps, "平均 prefill 速度 (tokens/sec)", "高いほど良い", "{:.0f}", None, False),
            (wall_sec, "合計経過時間 (秒・対数軸)", "短いほど良い", "{:.1f}秒", None, True),
        ]
    else:
        suptitle = "Local LLM Benchmark Comparison on AMD RX6600XT"
        panels = [
            (acc, "Accuracy (%)", "higher is better", "{:.1f}%", (0, 105), False),
            (gen_tps, "Mean Decode Speed (tok/s)", "higher is better", "{:.1f}", None, False),
            (prompt_tps, "Mean Prefill Speed (tok/s)", "higher is better", "{:.0f}", None, False),
            (wall_sec, "Total Wall Time (s, log scale)", "lower is better", "{:.1f}s", None, True),
        ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), dpi=300)
    fig.patch.set_facecolor("white")
    flat_axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    for ax, (values, title, direction, fmt, xlim, use_log) in zip(flat_axes, panels):
        ax.set_facecolor(PASTEL_BG)
        bars = ax.barh(
            y,
            values,
            height=0.58,
            color=colors,
            edgecolor=PASTEL_EDGE,
            linewidth=0.7,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, color=PASTEL_TEXT)
        ax.invert_yaxis()
        ax.set_title(f"{title} [{direction}]", loc="left", pad=8, color=PASTEL_TEXT)
        ax.grid(axis="x", which="both" if use_log else "major", zorder=0)
        ax.set_axisbelow(True)

        if use_log:
            ax.set_xscale("log")
            pos_vals = [v for v in values if v > 0]
            low = max(min(pos_vals) * 0.5, 0.1) if pos_vals else 0.1
            high = max(pos_vals) * 2.2 if pos_vals else 10.0
            ax.set_xlim(low, high)
            for bar, val in zip(bars, values):
                x_pos = max(val, low) * 1.08
                ax.text(
                    x_pos,
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=PASTEL_TEXT,
                )
        else:
            if xlim is not None:
                ax.set_xlim(*xlim)
            max_val = max(values) if values else 1.0
            if xlim is None:
                ax.set_xlim(0, max_val * 1.18 if max_val > 0 else 1.0)
            pad = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.02
            for bar, val in zip(bars, values):
                ax.text(
                    val + pad,
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=PASTEL_TEXT,
                )

    fig.suptitle(suptitle, y=0.98, color=PASTEL_TEXT)
    fig.tight_layout(rect=[0, 0, 1, 0.95], pad=1.8)

    out_file = out_dir / f"metrics_comparison_panel_{lang}.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved 4-metric comparison panel ({lang}) -> {out_file}")


def plot_normalized_spider(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    """Normalized radar chart where 1.0 = best in run; wall time is inverted so outer = faster."""
    import matplotlib.pyplot as plt

    apply_pastel_style(plt, lang)
    rows = load_jsonl(scoreboard_path)
    if not rows:
        return

    entries = deduplicate_entries(rows)
    show_backend = has_multiple_backends(entries)

    if lang == "ja":
        raw_metrics = {
            "正解率\n(高いほど良)": [float(r.get("accuracy_pct") or 0.0) for r in entries],
            "Decode 速度\n(高いほど良)": [float(r.get("mean_gen_tok_per_sec") or 0.0) for r in entries],
            "Prefill 速度\n(高いほど良)": [float(r.get("mean_prompt_tok_per_sec") or 0.0) for r in entries],
            "経過時間の短さ\n(短いほど良)": [float(r.get("total_wall_seconds") or 0.0) for r in entries],
        }
        title_text = "正規化スコア比較（1.0 = 今回最高）\n※経過時間は短いほど外側になります"
        low_key = "短いほど良"
    else:
        raw_metrics = {
            "Accuracy\n(higher=better)": [float(r.get("accuracy_pct") or 0.0) for r in entries],
            "Decode TPS\n(higher=better)": [float(r.get("mean_gen_tok_per_sec") or 0.0) for r in entries],
            "Prefill TPS\n(higher=better)": [float(r.get("mean_prompt_tok_per_sec") or 0.0) for r in entries],
            "Speed / Low Wall\n(lower wall=better)": [float(r.get("total_wall_seconds") or 0.0) for r in entries],
        }
        title_text = "Normalized Profile (1.0 = Best in current run)\nWall time is inverted so outer = faster"
        low_key = "lower wall"

    axis_names = list(raw_metrics.keys())
    num_axes = len(axis_names)
    angles = np.linspace(0, 2 * np.pi, num_axes, endpoint=False).tolist()
    angles += angles[:1]

    norm_series: List[List[float]] = [[] for _ in entries]
    for name, vals in raw_metrics.items():
        arr = np.array(vals, dtype=float)
        if low_key in name:
            positive = arr[arr > 0]
            if len(positive) > 0:
                best = positive.min()
                scores = np.where(arr > 0, np.clip(best / arr, 0.15, 1.0), 0.15)
            else:
                scores = np.full_like(arr, 0.5)
        else:
            max_v = arr.max() if arr.max() > 0 else 1.0
            scores = np.clip(arr / max_v, 0.15, 1.0)

        for idx, s in enumerate(scores):
            norm_series[idx].append(float(s))

    fig, ax = plt.subplots(figsize=(7.5, 7.0), dpi=300, subplot_kw={"polar": True})
    fig.patch.set_facecolor("white")
    ax.set_facecolor(PASTEL_BG)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axis_names, fontsize=9.5, color=PASTEL_TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="#5A6577")
    ax.grid(color=PASTEL_GRID, linestyle="--", linewidth=0.7)

    run_colors = build_run_colors(entries)
    for idx, row in enumerate(entries):
        color = run_colors[idx]
        vals = norm_series[idx] + norm_series[idx][:1]
        label = run_label(row, lang=lang, show_backend=show_backend)
        ax.plot(angles, vals, color=color, linewidth=2.0, label=label)
        ax.fill(angles, vals, color=color, alpha=0.22)

    ax.set_title(
        title_text,
        pad=24,
        fontsize=11,
        fontweight="bold",
        color=PASTEL_TEXT,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=PASTEL_GRID,
    )

    fig.tight_layout()
    out_file = out_dir / f"metrics_spider_normalized_{lang}.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved normalized spider chart ({lang}) -> {out_file}")


def plot_vram_timelines(vram_files: List[Path], out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt

    apply_pastel_style(plt, lang)
    first_rows = []
    loaded_series = []
    for path in vram_files:
        if not path.is_file():
            continue
        rows = load_jsonl(path)
        xs: List[int] = []
        ys: List[float] = []
        for idx, row in enumerate(rows, start=1):
            val = row.get("vram_used_mb")
            if val is not None:
                step = row.get("index") if isinstance(row.get("index"), int) else idx
                xs.append(step)
                ys.append(float(val))
        if xs and ys:
            first_rows.append(rows[0])
            loaded_series.append((rows[0] if rows else None, path.stem, xs, ys))

    show_backend = has_multiple_backends(first_rows)
    valid_series = [
        (run_label(row0, lang=lang, show_backend=show_backend) if row0 else stem, xs, ys)
        for row0, stem, xs, ys in loaded_series
    ]

    if not valid_series:
        print("No valid VRAM timeline samples found.")
        return

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(PASTEL_BG)
    ax.set_ylim(0, 8192)

    for idx, (title, xs, ys) in enumerate(valid_series):
        color = PASTEL_COLORS[idx % len(PASTEL_COLORS)]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=color,
            markeredgecolor=PASTEL_EDGE,
            markeredgewidth=0.4,
            label=title,
        )

    if lang == "ja":
        ax.set_title("評価アイテムごとの GPU VRAM 使用量推移", loc="left", pad=10, color=PASTEL_TEXT)
        ax.set_xlabel("アイテム番号")
        ax.set_ylabel("VRAM 使用量 (MB)")
    else:
        ax.set_title("GPU VRAM Trajectory Across Evaluation Items", loc="left", pad=10, color=PASTEL_TEXT)
        ax.set_xlabel("Item Index")
        ax.set_ylabel("VRAM Used (MB)")

    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", edgecolor=PASTEL_GRID, fontsize=8.5)

    fig.tight_layout()
    out_file = out_dir / f"vram_timeline_{lang}.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved VRAM timeline plot ({lang}) -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot pastel benchmark metrics and VRAM timelines in EN & JA.")
    parser.add_argument("--scoreboard", default="output/scoreboard.jsonl", help="Path to scoreboard.jsonl")
    parser.add_argument("--vram-logs", nargs="*", default=None, help="Optional *_vram.jsonl paths")
    parser.add_argument("--out-dir", default="output/plots", help="Directory to save PNG plots")
    parser.add_argument(
        "--include-spider",
        action="store_true",
        help="Also generate normalized spider charts in EN and JA",
    )
    args = parser.parse_args()

    scoreboard_path = Path(args.scoreboard)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vram_files = (
        [Path(p) for p in args.vram_logs]
        if args.vram_logs
        else sorted(scoreboard_path.parent.glob("*_vram.jsonl"))
    )

    for lang in ("en", "ja"):
        if scoreboard_path.is_file():
            plot_four_metrics_panel(scoreboard_path, out_dir, lang=lang)
            if args.include_spider:
                plot_normalized_spider(scoreboard_path, out_dir, lang=lang)
        else:
            print(f"Scoreboard not found: {scoreboard_path}")

        plot_vram_timelines(vram_files, out_dir, lang=lang)


if __name__ == "__main__":
    main()