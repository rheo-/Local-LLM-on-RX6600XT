import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# --- Style palette (Modern Tech preset; colourblind-safe 2-series pair) ---
OLLAMA_COLOR = "#1D4ED8"  # deep cobalt
OLLAMA_TEXT = "#1D4ED8"
LLAMACPP_COLOR = "#EA580C"  # vivid orange
LLAMACPP_TEXT = "#9A3412"  # darkened orange for legible small text on white
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#CBD5E1"
CARD_EDGE = "#CBD5E1"
CANVAS = "#F8FAFC"
CONNECTOR = "#94A3B8"
# Multi-series palette for the thinking stacked-bar chart: (bar fill, label text)
THINKING_COLORS = {
    "bonsai-2:9b": ("#1D4ED8", "#1D4ED8"),
    "granite4.2:8b": ("#EA580C", "#9A3412"),
    "qwen3.5:9b": ("#7C3AED", "#6D28D9"),
}
THINKING_FALLBACK = [
    ("#1D4ED8", "#1D4ED8"),
    ("#EA580C", "#9A3412"),
    ("#0D9488", "#0F766E"),
    ("#7C3AED", "#6D28D9"),
    ("#CA8A04", "#854D0E"),
]
# Stacked accuracy bars: incorrect segment + thinking-ON hatch (pattern, not colour)
INCORRECT = "#E2E8F0"
INCORRECT_TEXT = "#475569"
ON_HATCH = "///"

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
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    print(f"Saved {stem}.png -> {out_dir}")


def _fmt_wall(v: float) -> str:
    return f"{v:.0f}s" if v >= 100 else f"{v:.1f}".rstrip("0").rstrip(".") + "s"


def _value_labels(ax: Any, bars: Any, values: List[float], fmt, color, dy: float = 4) -> None:
    for bar, v in zip(bars, values):
        ax.annotate(
            fmt(v),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=color,
        )


def _inside_label(ax: Any, x: float, y: float, text: str, color: str, bbox_color: str = None) -> None:
    # bbox + stroke mask hatch lines behind text on hatched segments
    import matplotlib.patheffects as pe

    bbox = dict(facecolor=bbox_color, edgecolor="none", pad=1.6, alpha=0.92) if bbox_color else None
    effects = [pe.withStroke(linewidth=3.5, foreground=bbox_color)] if bbox_color else []
    ax.annotate(
        text,
        (x, y),
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=color,
        bbox=bbox,
        path_effects=effects,
        zorder=5,
    )


def plot_head_to_head(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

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
    width = 0.34

    def grouped(ax, key, fmt, log=False):
        vo = [float(ro[key]) for _, _, ro, _ in pairs]
        vl = [float(rl[key]) for _, _, _, rl in pairs]
        xs = range(len(pairs))
        hatch = [ON_HATCH if think is True else "" for _, think, _, _ in pairs]
        common = {"width": width, "edgecolor": "white", "linewidth": 0.8, "zorder": 3}
        if log:
            ax.set_yscale("log")
            ax.set_ylim(10, 16000)
            ax.set_yticks([10, 100, 1000, 10000])
            ax.set_yticklabels(["10", "100", "1,000", "10,000"])
            ax.tick_params(axis="y", which="minor", length=0)
            bo = ax.bar([x - width / 2 - 0.02 for x in xs], vo, bottom=10, color=OLLAMA_COLOR, **common)
            bl = ax.bar([x + width / 2 + 0.02 for x in xs], vl, bottom=10, color=LLAMACPP_COLOR, **common)
            for bars, vals, col in ((bo, vo, OLLAMA_COLOR), (bl, vl, LLAMACPP_TEXT)):
                for bar, v in zip(bars, vals):
                    ax.annotate(
                        fmt(v), (bar.get_x() + bar.get_width() / 2, v),
                        xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, fontweight="bold", color=col,
                    )
        else:
            hi = max(vo + vl)
            ax.set_ylim(0, hi * 1.22)
            bo = ax.bar([x - width / 2 - 0.02 for x in xs], vo, color=OLLAMA_COLOR, **common)
            bl = ax.bar([x + width / 2 + 0.02 for x in xs], vl, color=LLAMACPP_COLOR, **common)
            _value_labels(ax, bo, vo, fmt, OLLAMA_COLOR)
            _value_labels(ax, bl, vl, fmt, LLAMACPP_TEXT)
        for i, h in enumerate(hatch):
            if h:
                for bars in (bo, bl):
                    bars[i].set_hatch(h)
                    bars[i].set_edgecolor("#F8FAFC")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=300)
    fig.patch.set_facecolor(CANVAS)
    fig.text(
        0.045, 0.975,
        "RX 6600 XTでOllamaとllama.cppは同等の正解率" if ja else "Ollama vs llama.cpp: a tie on accuracy",
        fontsize=17, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.045, 0.93,
        (
            "JMMLU n=100 · 各ペアで同一プロンプト・デコーディング · llama.cppはflash-attention無効"
            if ja
            else "JMMLU n=100 · identical prompts & decoding within each pair · llama.cpp runs with flash-attention off"
        ),
        fontsize=10.5, color=MUTED, va="top",
    )

    handles = [
        Patch(facecolor=OLLAMA_COLOR, edgecolor="white", label="Ollama"),
        Patch(facecolor=LLAMACPP_COLOR, edgecolor="white", label="llama.cpp"),
        Patch(facecolor=INCORRECT, edgecolor="white", label="incorrect" if not ja else "不正解"),
        Patch(facecolor="#E2E8F0", edgecolor="#334155", hatch=ON_HATCH, label="思考ON" if ja else "thinking ON"),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.893),
        ncol=4, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(INK)
        text.set_fontweight("bold")

    # Panel 1: accuracy stacked correct + incorrect = 100%
    ax = axes.flat[0]
    style_card(ax)
    ax.set_title("正解率（%）· 高いほど良い" if ja else "Accuracy (%) · higher is better", loc="left", color=INK, pad=8)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.55, len(pairs) - 1 + 0.55)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels(pair_labels[: len(pairs)], color=INK)
    for i, (_, think, ro, rl) in enumerate(pairs):
        hatch = ON_HATCH if think is True else ""
        for offset, row, color in ((-width / 2 - 0.02, ro, OLLAMA_COLOR), (width / 2 + 0.02, rl, LLAMACPP_COLOR)):
            correct = float(row["accuracy_pct"])
            incorrect = 100.0 - correct
            edge = "#F8FAFC" if hatch else "white"
            ax.bar(i + offset, correct, width=width, color=color, edgecolor=edge, linewidth=0.8, hatch=hatch, zorder=3)
            ax.bar(i + offset, incorrect, width=width, bottom=correct, color=INCORRECT, edgecolor=edge, linewidth=0.8, hatch=hatch, zorder=3)
            _inside_label(ax, i + offset, correct / 2, f"{correct:.0f}%", "white", bbox_color=color if hatch else None)
            _inside_label(ax, i + offset, correct + incorrect / 2, f"{incorrect:.0f}%", INCORRECT_TEXT, bbox_color=INCORRECT if hatch else None)

    panels = [
        (axes.flat[1], "デコード速度（tok/s）· 高いほど良い" if ja else "Decode speed (tok/s) · higher is better", "mean_gen_tok_per_sec", lambda v: f"{v:.0f}", False),
        (axes.flat[2], "プリフィル速度（tok/s）· 高いほど良い" if ja else "Prefill speed (tok/s) · higher is better", "mean_prompt_tok_per_sec", lambda v: f"{v:.0f}", False),
        (axes.flat[3], "総時間（秒・対数）· 低いほど良い" if ja else "Wall time (s, log scale) · lower is better", "total_wall_seconds", _fmt_wall, True),
    ]
    for ax, title, key, fmt, log in panels:
        style_card(ax)
        ax.set_title(title, loc="left", color=INK, pad=8)
        ax.set_xlim(-0.55, len(pairs) - 1 + 0.55)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels(pair_labels[: len(pairs)], color=INK)
        grouped(ax, key, fmt, log=log)

    fig.text(
        0.045, 0.012,
        (
            "正解率バーは正解+不正解=100%に積み上げ · 速度/総時間は独立測定のためグループバー（合計なし）· ハッチ = 思考ON · n=100/設定（±約9pt）· 総時間は対数軸"
            if ja
            else "Accuracy stacks correct+incorrect=100% per run · speed/wall are grouped bars (no stacked total -- independent measurements) · hatch = thinking ON · n=100 per config (±~9pt) · wall time on log scale"
        ),
        fontsize=9, color=MUTED, va="bottom",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.09, hspace=0.55, wspace=0.16)
    save_fig(fig, out_dir, f"head_to_head_{lang}")
    plt.close(fig)


def plot_thinking_effect(scoreboard_path: Path, out_dir: Path, lang: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch


    apply_style(plt, lang)
    slopes = thinking_slopes(load_jsonl(scoreboard_path))
    if not slopes:
        print(f"No thinking on/off pairs in {scoreboard_path}")
        return

    ja = lang == "ja"
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=300)
    fig.patch.set_facecolor(CANVAS)
    style_card(ax)
    fig.text(
        0.055, 0.97,
        "思考モードの効果はモデルにより大きく異なる" if ja else "Thinking helps some models, hurts others",
        fontsize=16, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.055, 0.91,
        "JMMLU n=100 · Ollama · 積み上げバー: 正解+不正解=100%" if ja else "JMMLU n=100 · Ollama · correct+incorrect=100%",
        fontsize=10.5, color=MUTED, va="top",
    )
    handles = [
        Patch(
            facecolor=THINKING_COLORS.get(model, THINKING_FALLBACK[i % len(THINKING_FALLBACK)])[0],
            edgecolor="white", label=f"{model} correct" if not ja else f"{model} 正解",
        )
        for i, (model, _, _) in enumerate(slopes)
    ] + [
        Patch(facecolor=INCORRECT, edgecolor="white", label="incorrect" if not ja else "不正解"),
        Patch(facecolor="#E2E8F0", edgecolor="#334155", hatch=ON_HATCH, label="思考ON" if ja else "thinking ON"),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.858),
        ncol=len(handles), frameon=False, fontsize=9, handletextpad=0.4, columnspacing=1.2,
    )
    for text in legend.get_texts():
        text.set_color(INK)
        text.set_fontweight("bold")

    ax.set_xlim(-0.6, len(slopes) - 1 + 0.6)
    ax.set_ylim(0, 118)
    ax.set_xticks(range(len(slopes)))
    ax.set_xticklabels(
        [f"{m}\nOFF → ON" for m, _, _ in slopes], color=INK
    )
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Accuracy (%)" if not ja else "正解率（%）", color=MUTED)

    for i, (model, off, on) in enumerate(slopes):
        color, text_color = THINKING_COLORS.get(model, THINKING_FALLBACK[i % len(THINKING_FALLBACK)])
        for offset, row, hatch in ((-width / 2 - 0.02, off, ""), (width / 2 + 0.02, on, ON_HATCH)):
            correct = float(row["accuracy_pct"])
            incorrect = 100.0 - correct
            edge = "#F8FAFC" if hatch else "white"
            ax.bar(i + offset, correct, width=width, color=color, edgecolor=edge, linewidth=0.8, hatch=hatch, zorder=3)
            ax.bar(i + offset, incorrect, width=width, bottom=correct, color=INCORRECT, edgecolor=edge, linewidth=0.8, hatch=hatch, zorder=3)
            _inside_label(ax, i + offset, correct / 2, f"{correct:.0f}%", "white", bbox_color=color if hatch else None)
            _inside_label(ax, i + offset, correct + incorrect / 2, f"{incorrect:.0f}%", INCORRECT_TEXT, bbox_color=INCORRECT if hatch else None)
        delta = float(on["accuracy_pct"]) - float(off["accuracy_pct"])
        ax.annotate(
            f"{delta:+.0f}pt",
            (i + width / 2 + 0.02, 104),
            ha="center", va="bottom", fontsize=11, fontweight="bold", color=text_color,
        )

    fig.text(
        0.055, 0.015,
        "Ollamaのみ · 各バー正解+不正解=100% · ハッチ = 思考ON · 各設定 n=100 · graniteはこのサンプルで思考時に38pt低下"
        if ja
        else "Ollama only · each bar stacks correct+incorrect=100% · hatch = thinking ON · n=100 per config · granite drops 38pts with thinking on this sample",
        fontsize=9, color=MUTED, va="bottom",
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.775, bottom=0.14)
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

    import statistics

    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=300)
    fig.patch.set_facecolor(CANVAS)
    style_card(ax)
    fig.text(
        0.045, 0.97,
        "VRAMはほぼ一定：レベルはモデルで決まる" if ja else "VRAM stays flat: the model sets the level",
        fontsize=16, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.045, 0.908,
        "ヘッド・トゥ・ヘッド設定 · 各アイテム後にサンプリング · 末尾ラベルは中央値"
        if ja
        else "Head-to-head configs · sampled after each item · end labels = median VRAM",
        fontsize=10.5, color=MUTED, va="top",
    )

    def short_label(key) -> str:
        model, backend, think = key
        short = model.split(":")[0].replace("gemma3", "gemma").replace("qwen3.5", "qwen")
        suffix = "·ON" if think is True else ("·OFF" if think is False else "")
        return f"{short}{suffix} · {'llama.cpp' if backend == 'llama.cpp' else 'Ollama'}"

    def pattern(think) -> str:
        # Pattern encodes thinking mode: solid = ON, dashed = OFF, dotted = default.
        return "-" if think is True else ("--" if think is False else ":")

    max_x = max(max(xs) for _, _, xs, _ in series)
    max_y = max(max(ys) for _, _, _, ys in series)
    y_top = int(-(-max_y // 1000) * 1000)  # ceil to nearest 1,000 MB
    ax.set_xlim(0, max_x * 1.17)
    ax.set_ylim(0, y_top * 1.03)
    y_ticks = list(range(0, y_top + 1, 2000))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{v:,}" for v in y_ticks])
    ax.set_xticks(sorted({0, 20, 40, 60, 80, max_x}))
    ax.set_xlabel("Item" if not ja else "アイテム", color=MUTED)
    ax.set_ylabel("VRAM (MB)", color=MUTED)

    def _series_order(item):
        (model, backend, think), _stem, _xs, _ys = item
        pair_idx = HEAD_TO_HEAD_KEYS.index((model, think)) if (model, think) in HEAD_TO_HEAD_KEYS else 99
        return (pair_idx, 0 if backend == "ollama" else 1)

    series.sort(key=_series_order)
    # Near-coincident medians (qwen Ollama OFF 7,014 vs ON 7,050 MB; llama.cpp
    # OFF 6,533 vs ON 6,690 MB) get vertical label nudges so both values stay readable.
    def label_dy(model, backend, think) -> int:
        if model != "qwen3.5:9b":
            return 0
        return (16 if think is True else -16) if backend == "ollama" else (15 if think is True else -15)
    handles = []
    for key, _stem, xs, ys in series:
        model, backend, think = key
        color = OLLAMA_COLOR if backend == "ollama" else LLAMACPP_COLOR
        text_color = OLLAMA_TEXT if backend == "ollama" else LLAMACPP_TEXT
        linestyle = pattern(think)
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=2.3, alpha=0.95, zorder=2)
        ax.scatter([xs[-1]], [ys[-1]], s=48, color=color, edgecolor="white", linewidth=1.1, zorder=3)
        median = statistics.median(ys)
        ax.annotate(
            f"{median:,.0f}",
            (xs[-1], median),
            xytext=(8, label_dy(model, backend, think)),
            textcoords="offset points",
            ha="left", va="center", fontsize=10, fontweight="bold", color=text_color, zorder=4,
        )
        handles.append(
            Line2D([], [], color=color, linestyle=linestyle, linewidth=2.3, label=short_label(key))
        )

    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.855),
        ncol=3, frameon=False, fontsize=9.5,
    )
    for text in legend.get_texts():
        text.set_color(INK)
        text.set_fontweight("bold")
    fig.text(
        0.045, 0.012,
        (
            "色 = バックエンド（青 = Ollama、オレンジ = llama.cpp）· パターン = 思考モード（実線 = ON、破線 = OFF、点線 = デフォルト）· 末尾ラベル = 中央値VRAM · n=100アイテム/設定 · 出典: output/scores/*_vram.jsonl"
            if ja
            else "Colour = backend (blue = Ollama, orange = llama.cpp) · Pattern = thinking mode (solid = ON, dashed = OFF, dotted = default) · End labels = median VRAM · n=100 items per config · Source: output/scores/*_vram.jsonl"
        ),
        fontsize=9, color=MUTED, va="bottom",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.13)
    # VRAM appendix: PNG only, like the main figures.
    fig.savefig(out_dir / f"vram_timeline_{lang}.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    print(f"Saved vram_timeline_{lang}.png -> {out_dir}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark figures (EN & JA) in the Modern Tech cobalt/orange style.")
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
