import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- Style palette ---
OLLAMA_COLOR = "#95BDD7"
OLLAMA_TEXT = "#2E6B8F"  # darkened variant of the fill, for legible text/lines on white
LLAMACPP_COLOR = "#F9E8A2"
LLAMACPP_TEXT = "#8F711F"  # darkened variant of the fill, for legible text/lines on white
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#CBD5E1"
CARD_EDGE = "#CBD5E1"
CANVAS = "#F8FAFC"
CONNECTOR = "#94A3B8"

HEAD_TO_HEAD_KEYS: List[Tuple[str, Optional[bool]]] = [
    ("gemma3:4b", None),
    ("qwen3.5:9b", False),
    ("qwen3.5:9b", True),
]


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


def deduplicate_entries(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Latest row per (model, backend, think)."""
    latest_by_key: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = (row.get("model"), entry_backend(row), str(row.get("think")))
        latest_by_key[key] = row
    return list(latest_by_key.values())


def head_to_head_pairs(
    rows: List[Dict[str, Any]],
) -> List[Tuple[str, Optional[bool], Dict[str, Any], Dict[str, Any]]]:
    """(model, think, ollama_row, llama.cpp_row) for complete head-to-head pairs."""
    by_key = {
        (r.get("model"), entry_backend(r), r.get("think")): r
        for r in deduplicate_entries(rows)
    }
    pairs = []
    for model, think in HEAD_TO_HEAD_KEYS:
        ollama = by_key.get((model, "ollama", think))
        llama = by_key.get((model, "llama.cpp", think))
        if ollama is not None and llama is not None:
            pairs.append((model, think, ollama, llama))
    return pairs


def thinking_slopes(
    rows: List[Dict[str, Any]],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """(model, think_off_row, think_on_row) for Ollama models with both modes."""
    by_key = {
        (r.get("model"), entry_backend(r), r.get("think")): r
        for r in deduplicate_entries(rows)
    }
    models: List[str] = []
    for row in rows:
        model = str(row.get("model", "unknown"))
        if model not in models:
            models.append(model)
    slopes = []
    for model in models:
        off = by_key.get((model, "ollama", False))
        on = by_key.get((model, "ollama", True))
        if off is not None and on is not None:
            slopes.append((model, off, on))
    return slopes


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
    font_stack.extend(["Inter", "IBM Plex Sans", "Noto Sans", "Liberation Sans", "DejaVu Sans"])
    if chosen_jp and chosen_jp not in font_stack:
        font_stack.append(chosen_jp)

    plt.rcParams["font.sans-serif"] = font_stack
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False


def apply_style(plt: Any, lang: str) -> None:
    configure_font(plt, lang)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 9.5,
            "figure.titlesize": 16,
            "figure.titleweight": "bold",
            "axes.edgecolor": CARD_EDGE,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
        }
    )


def style_card(ax: Any) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.grid(True, axis="y")
    ax.tick_params(axis="both", colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(CARD_EDGE)
        spine.set_linewidth(0.8)


def save_fig(fig: Any, out_dir: Path, stem: str) -> None:
    for ext in ("png", "svg", "pdf"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.25}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out_dir / f"{stem}.{ext}", **kwargs)
    print(f"Saved {stem} (png/svg/pdf) -> {out_dir}")


def _fmt_wall(v: float) -> str:
    return f"{v:.0f}s" if v >= 100 else f"{v:.1f}".rstrip("0").rstrip(".") + "s"


def plot_head_to_head(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_style(plt, lang)
    pairs = head_to_head_pairs(load_jsonl(scoreboard_path))
    if not pairs:
        print(f"No complete head-to-head pairs in {scoreboard_path}")
        return

    ja = lang == "ja"
    pair_labels = (
        ["gemma3:4b", "qwen3.5:9b\n思考OFF", "qwen3.5:9b\n思考ON"]
        if ja
        else ["gemma3:4b", "qwen3.5:9b\nthink OFF", "qwen3.5:9b\nthink ON"]
    )
    metrics = [
        (
            "正解率（%）· 高いほど良い" if ja else "Accuracy (%) · higher is better",
            "accuracy_pct",
            lambda v: f"{v:.0f}%",
            (0, 112),
        ),
        (
            "デコード速度（tok/s）· 高いほど良い" if ja else "Decode speed (tok/s) · higher is better",
            "mean_gen_tok_per_sec",
            lambda v: f"{v:.0f}",
            None,
        ),
        (
            "プリフィル速度（tok/s）· 高いほど良い" if ja else "Prefill speed (tok/s) · higher is better",
            "mean_prompt_tok_per_sec",
            lambda v: f"{v:.0f}",
            None,
        ),
        (
            "総時間（秒・対数）· 低いほど良い" if ja else "Wall time (s, log scale) · lower is better",
            "total_wall_seconds",
            _fmt_wall,
            "log",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=300)
    fig.patch.set_facecolor(CANVAS)

    title = "RX 6600 XTでOllamaとllama.cppは同等の正解率" if ja else "Ollama vs llama.cpp: a tie on accuracy"
    subtitle = (
        "JMMLU n=100 · 各ペアで同一プロンプト・デコーディング · llama.cppはflash-attention無効"
        if ja
        else "JMMLU n=100 · identical prompts & decoding within each pair · llama.cpp runs with flash-attention off"
    )
    fig.text(0.045, 0.975, title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.045, 0.94, subtitle, fontsize=10.5, color=MUTED, va="top")

    handles = [
        Line2D([], [], marker="o", linestyle="", color=OLLAMA_COLOR, markersize=9, label="Ollama"),
        Line2D([], [], marker="o", linestyle="", color=LLAMACPP_COLOR, markersize=9, label="llama.cpp"),
        Line2D(
            [], [], marker="s", linestyle="", markerfacecolor="#475569",
            markeredgecolor=INK, markersize=8,
            label="思考ON" if ja else "thinking ON",
        ),
        Line2D(
            [], [], marker="o", linestyle="", markerfacecolor="#475569",
            markeredgecolor=INK, markersize=8,
            label="OFF／デフォルト" if ja else "OFF / default",
        ),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.918),
        ncol=4, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(INK)
        text.set_fontweight("bold")

    for ax, (metric_title, key, fmt, ylim_spec) in zip(axes.flat, metrics):
        style_card(ax)
        ax.set_title(metric_title, loc="left", color=INK, pad=8)
        ax.set_xlim(-0.55, len(pairs) - 1 + 0.55)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels(pair_labels[: len(pairs)], color=INK)

        if ylim_spec == "log":
            ax.set_yscale("log")
            ax.set_ylim(8, 16000)
            ax.set_yticks([10, 100, 1000, 10000])
            ax.set_yticklabels(["10", "100", "1,000", "10,000"])
            ax.tick_params(axis="y", which="minor", length=0)
        elif ylim_spec is not None:
            ax.set_ylim(*ylim_spec)
        else:
            hi = max(
                float(row[key]) for _, _, ro, rl in pairs for row in (ro, rl)
            )
            ax.set_ylim(0, hi * 1.28)

        for x, (model, think, ro, rl) in enumerate(pairs):
            vo, vl = float(ro[key]), float(rl[key])
            xo, xl = x - 0.14, x + 0.14
            ax.plot(
                [xo, xl], [vo, vl], color=CONNECTOR, alpha=0.55,
                linewidth=2.2, zorder=1, solid_capstyle="round",
            )
            marker = "s" if think is True else "o"
            for value, backend_color, text_color, xx, dx in (
                (vo, OLLAMA_COLOR, OLLAMA_TEXT, xo, -13),
                (vl, LLAMACPP_COLOR, LLAMACPP_TEXT, xl, 13),
            ):
                ax.scatter(
                    [xx], [value], s=165, marker=marker, color=backend_color,
                    edgecolor=INK, linewidth=0.8, zorder=3,
                )
                ax.annotate(
                    fmt(value), (xx, value),
                    textcoords="offset points", xytext=(dx, 9),
                    ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color=text_color,
                )

    fig.text(
        0.045, 0.012,
        (
            "マーカー形状: 四角 = 思考ON、丸 = OFF／デフォルト · カラー: 水色 = Ollama、淡い金色 = llama.cpp · n=100/設定（正解率ノイズ ±約9pt）"
            if ja
            else "Marker shape: square = thinking ON, circle = OFF/default · Colour: soft blue = Ollama, pale gold = llama.cpp · n=100 per config (±~9pt accuracy noise)"
        ),
        fontsize=9, color=MUTED, va="bottom",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.09, hspace=0.55, wspace=0.16)
    save_fig(fig, out_dir, f"head_to_head_{lang}")
    plt.close(fig)


def plot_thinking_effect(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt

    apply_style(plt, lang)
    slopes = thinking_slopes(load_jsonl(scoreboard_path))
    if not slopes:
        print(f"No thinking on/off slope pairs in {scoreboard_path}")
        return

    ja = lang == "ja"
    colors = {"bonsai-2:9b": OLLAMA_TEXT, "granite4.2:8b": LLAMACPP_TEXT, "qwen3.5:9b": "#522D60"}

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    fig.patch.set_facecolor(CANVAS)
    style_card(ax)
    fig.text(
        0.055, 0.97,
        "思考モードの効果はモデルにより大きく異なる" if ja else "Thinking helps some models, hurts others",
        fontsize=16, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.055, 0.925,
        "JMMLU n=100 · Ollama · 正解率: 思考OFFからONへ" if ja else "JMMLU n=100 · Ollama · accuracy, think OFF to ON",
        fontsize=10.5, color=MUTED, va="top",
    )

    ax.set_xlim(-0.35, 1.75)
    ax.set_ylim(15, 92)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["思考OFF" if ja else "think OFF", "思考ON" if ja else "think ON"], color=INK)
    ax.set_yticks([20, 40, 60, 80])
    ax.set_ylabel("Accuracy (%)" if not ja else "正解率（%）", color=MUTED)

    # Per-model label nudges (points) so near-coincident endpoints stay legible:
    # (off_value_dy, on_value_dy, model_label_dy)
    nudges = {
        "bonsai-2:9b": (-12, 12, 16),
        "granite4.2:8b": (12, 0, 0),
        "qwen3.5:9b": (0, -16, -20),
    }
    for model, off, on in slopes:
        vo, vn = float(off["accuracy_pct"]), float(on["accuracy_pct"])
        color = colors.get(model, OLLAMA_TEXT)
        off_dy, on_dy, label_dy = nudges.get(model, (0, 0, 0))
        ax.plot([0, 1], [vo, vn], color=color, linewidth=2.6, zorder=2, solid_capstyle="round")
        ax.scatter([0, 1], [vo, vn], s=130, color=color, edgecolor=INK, linewidth=0.8, zorder=3)
        ax.annotate(
            f"{vo:.0f}%", (0, vo), textcoords="offset points", xytext=(-10, off_dy),
            ha="right", va="center", fontsize=10.5, fontweight="bold", color=color,
        )
        delta = vn - vo
        ax.annotate(
            f"{vn:.0f}%", (1, vn), textcoords="offset points", xytext=(10, on_dy),
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=color,
        )
        ax.annotate(
            f"{model}  {delta:+.0f}pt", (1, vn), textcoords="offset points", xytext=(52, label_dy),
            ha="left", va="center", fontsize=10.5, fontweight="bold", color=color,
        )

    fig.text(
        0.055, 0.015,
        "Ollamaのみ · 各設定 n=100 · graniteはこのサンプルで思考時に38pt低下"
        if ja
        else "Ollama only · n=100 per config · granite drops 38pts with thinking on this sample",
        fontsize=9, color=MUTED, va="bottom",
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.13)
    save_fig(fig, out_dir, f"thinking_effect_{lang}")
    plt.close(fig)


def plot_vram_timelines(vram_files: List[Path], out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_style(plt, lang)
    ja = lang == "ja"
    wanted = {(m, b, t) for m, t in HEAD_TO_HEAD_KEYS for b in ("ollama", "llama.cpp")}

    series = []
    for path in vram_files:
        if not path.is_file():
            continue
        rows = load_jsonl(path)
        if not rows:
            continue
        first = rows[0]
        key = (str(first.get("model")), entry_backend(first), first.get("think"))
        xs, ys = [], []
        for idx, row in enumerate(rows, start=1):
            val = row.get("vram_used_mb")
            if val is not None:
                xs.append(row.get("index") if isinstance(row.get("index"), int) else idx)
                ys.append(float(val))
        if xs and ys and (not wanted or key in wanted):
            series.append((key, path.stem, xs, ys))

    if not series:
        print("No valid VRAM timeline samples found.")
        return

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=300)
    fig.patch.set_facecolor(CANVAS)
    style_card(ax)
    fig.text(
        0.045, 0.97,
        "評価中のGPU VRAM使用量" if ja else "GPU VRAM during evaluation",
        fontsize=15, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.045, 0.92,
        "ヘッド・トゥ・ヘッド設定 · 各アイテム後にサンプリング" if ja else "Head-to-head configs · sampled after each item",
        fontsize=10.5, color=MUTED, va="top",
    )

    def short_label(key) -> str:
        model, backend, think = key
        short = model.split(":")[0].replace("gemma3", "gemma").replace("qwen3.5", "qwen")
        suffix = "·ON" if think is True else ("·OFF" if think is False else "")
        return f"{short}{suffix} · {'llama.cpp' if backend == 'llama.cpp' else 'Ollama'}"

    max_x = max(max(xs) for _, _, xs, _ in series)
    ax.set_xlim(0, max_x * 1.02)
    ax.set_ylim(0, 8200)
    ax.set_yticks([0, 2000, 4000, 6000, 8000])
    ax.set_yticklabels(["0", "2,000", "4,000", "6,000", "8,000"])
    ax.set_xlabel("Item" if not ja else "アイテム", color=MUTED)
    ax.set_ylabel("VRAM (MB)", color=MUTED)

    def _series_order(item):
        (model, backend, think), _stem, _xs, _ys = item
        pair_idx = HEAD_TO_HEAD_KEYS.index((model, think)) if (model, think) in HEAD_TO_HEAD_KEYS else 99
        return (pair_idx, 0 if backend == "ollama" else 1)

    series.sort(key=_series_order)
    handles = []
    for key, _stem, xs, ys in series:
        model, backend, think = key
        color = OLLAMA_TEXT if backend == "ollama" else LLAMACPP_TEXT
        linestyle = "-" if think is True else "--"
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=2.0, alpha=0.9)
        handles.append(
            Line2D([], [], color=color, linestyle=linestyle, linewidth=2.0, label=short_label(key))
        )

    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.895),
        ncol=3, frameon=False, fontsize=9.5,
    )
    for text in legend.get_texts():
        text.set_color(INK)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.15)
    # VRAM appendix: PNG only (SVG/PDF are provided for the two main figures).
    fig.savefig(out_dir / f"vram_timeline_{lang}.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    print(f"Saved vram_timeline_{lang}.png -> {out_dir}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark figures (EN & JA) in the soft-blue/pale-gold style.")
    parser.add_argument("--scoreboard", default="output/scoreboard.jsonl", help="Path to scoreboard.jsonl")
    parser.add_argument("--vram-logs", nargs="*", default=None, help="Optional *_vram.jsonl paths")
    parser.add_argument("--out-dir", default="output/plots", help="Directory to save figures")
    parser.add_argument(
        "--include-spider",
        action="store_true",
        help="(deprecated, ignored) formerly enabled the normalized spider chart",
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
            plot_head_to_head(scoreboard_path, out_dir, lang=lang)
            plot_thinking_effect(scoreboard_path, out_dir, lang=lang)
        else:
            print(f"Scoreboard not found: {scoreboard_path}")

        plot_vram_timelines(vram_files, out_dir, lang=lang)


if __name__ == "__main__":
    main()
