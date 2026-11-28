# Local-LLM-on-RX6600XT

[English](README.md) | [日本語](README_ja.md)

I evaluated how local LLMs perform on a consumer-grade AMD **Radeon RX6600XT** (8GB GDDR6, RDNA 2 / `gfx1032`). I used Japanese multiple-choice questions from the **JMMLU** dataset, and compared **thinking (`think=true`)** and **non-thinking (`think=false`)** inference modes.

## Main Idea

- **Environment & packaging:** Manage Python dependencies cleanly with `uv`.
- **Japanese evaluation:** Sample questions from [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) to measure Japanese language understanding and reasoning accuracy.
- **Thinking-mode comparison:** Compare accuracy, generation speed (`tokens/sec`), prompt processing speed, wall-clock latency, and AMD GPU VRAM trajectory with thinking enabled vs. disabled.

---

## Hardware & Software Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 6600 XT (8GB GDDR6, RDNA 2 / `gfx1032`) |
| **ROCm Override** | `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| **Inference Runtime** | Ollama |
| **Python Manager** | `uv` (Python 3.12+) |

---

## Quickstart

### 0. ROCm and Ollama Setup

Create and activate a virtual environment with `uv`:

```bash
uv venv -p 3.14
source .venv/bin/activate
uv pip install matplotlib numpy
```

*(For Python 3.14, make sure `matplotlib` and `numpy` wheels are available for your platform.)*

Install ROCm and `rocm-smi`:

```bash
sudo apt update && sudo apt install -y rocm rocm-smi
```

Grant GPU access to your user and reboot:

```bash
sudo usermod -a -G render,video "$USER"
sudo reboot
```

Verify that ROCm detects your GPU:

```bash
rocminfo | grep -i "gfx"
rocm-smi
```

Install Ollama:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama -v
```

Because the RX 6600 XT (`gfx1032`) is not officially listed in ROCm's default target matrix, set `HSA_OVERRIDE_GFX_VERSION=10.3.0`. To persist this for the background Ollama service:

```bash
sudo systemctl edit ollama.service
```

Add the following lines, save, and restart Ollama:

```ini
[Service]
Environment="HSA_OVERRIDE_GFX_VERSION=10.3.0"
```

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

Alternatively, test manually in the CLI:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 ollama run gemma3:4b
```

After the model downloads, you can chat with it directly in the CLI:

![screenshot-of-the-cli](assets/Screenshot-CLI.png)

---

### 1. Pull Model Weights

Pull the models you want to benchmark (ensure each fits comfortably within 8GB VRAM):

```bash
ollama pull gemma3:4b
ollama pull granite4.2:8b
ollama pull qwen3.5:9b
ollama pull bonsai-2:9b
```

*(Optional)* Check which thinking parameters each model exposes via Ollama's `/api/show` endpoint:

```bash
python scripts/check_thinking_support.py
```

---

### 2. Prepare Dataset

Start with a small smoke-test file (`data/test_qa.jsonl`) to verify your pipeline end-to-end, or build a stratified sample directly from `nlp-waseda/JMMLU`:

```bash
python scripts/prepare_dataset.py \
  --zip-path data/jmmlu_raw/JMMLU.zip \
  --extract-dir data/jmmlu_raw/extracted \
  --output data/jmmlu_sample_qa.jsonl \
  --limit 100 \
  --seed 42
```

Each JSONL line follows the schema:

```json
{"id": "abstract_algebra_42", "subject": "abstract_algebra", "prompt": "...", "answer": "A"}
```

---

### 3. Run or Reproduce Benchmark

Run a single model or a comma-separated list of `model:think` configurations (`true`, `false`, or omit for model default). Models are unloaded (`ollama stop`) after each run so VRAM measurements remain isolated:

```bash
bash run_benchmark.sh \
  --dataset data/jmmlu_sample_qa.jsonl \
  --models "granite4.2:8b:true,granite4.2:8b:false,qwen3.5:9b:true,qwen3.5:9b:false,bonsai-2:9b:true,bonsai-2:9b:false" \
  --limit 100
```

Or run the full pipeline script (`main.sh`), which downloads JMMLU if needed and executes the configured runs:

```bash
bash main.sh
```

**Generated Outputs (`output/`):**
- `<model>_<think>_results.jsonl`: Per-item predictions, correctness, extracted `<think>` reasoning, token counts, and latency.
- `<model>_<think>_vram.jsonl`: Chronological GPU VRAM samples (`MB`) across items.
- `<model>_<think>_summary.json`: Run-level summary metrics and dataset SHA-256 fingerprint.
- `scoreboard.jsonl`: Append-only cross-model comparison log.

---

### 4. Plot Results

Generate publication-style pastel comparison figures in both **English (`*_en.png`)** and **Japanese (`*_ja.png`)**:

```bash
python scripts/plot_results.py \
  --scoreboard output/scoreboard.jsonl \
  --out-dir output/plots \
  --include-spider
```

**Generated Figures (`output/plots/`):**
- `metrics_comparison_panel_en.png` / `metrics_comparison_panel_ja.png`: 4-panel horizontal bar chart comparing Accuracy (%), Mean Generation Speed (`tok/s`), Mean Prompt Speed (`tok/s`), and Total Wall Time (`s`).
- `vram_timeline_en.png` / `vram_timeline_ja.png`: Item-by-item GPU VRAM usage trajectory (`MB`).
- `metrics_spider_normalized_en.png` / `metrics_spider_normalized_ja.png`: Normalized 4-axis radar profile (`1.0` = best in batch, with wall time inverted so outer = faster).

---

## Project Structure

```text
.
├── assets/
│   └── Screenshot-CLI.png
├── data/
│   ├── test_qa.jsonl
│   └── jmmlu_sample_qa.jsonl
├── output/
│   ├── scores/
│   │   └──scoreboard.jsonl
│   └── plots/
├── scripts/
│   ├── prepare_dataset.py
│   ├── benchmark_models.py
│   ├── check_thinking_support.py
│   └── plot_results.py
├── download_and_sample_jmmlu.sh
├── generate_plots.sh
├── run_benchmark.sh
├── LICENSE
├── pyproject.toml
├── README.md
└── README_ja.md
```

---

## Acknowledgements

- **JMMLU Dataset:** This project uses questions sampled from [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) by Kawahara Lab (Waseda University). The JMMLU dataset is distributed under **CC BY-NC-ND 4.0** (with non-commercial subjects licensed under CC BY-NC-ND 4.0 and the remaining subjects under CC BY-SA 4.0; commercial use is restricted to language model research and evaluation).
- **Ollama & ROCm:** Local inference powered by [Ollama](https://ollama.com/) on AMD ROCm.