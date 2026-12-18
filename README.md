# Local-LLM-on-RX6600XT

[English](README.md) | [日本語](README_ja.md)

I evaluated how local LLMs perform on a consumer-grade AMD **Radeon RX6600XT** (8GB GDDR6, RDNA 2 / `gfx1032`). I used Japanese multiple-choice questions from the **JMMLU** dataset, and compared **thinking (`think=true`)** and **non-thinking (`think=false`)** inference modes — first on Ollama, then in a head-to-head against **llama.cpp** serving the same models. See [Results](#results).

## Contents

- [Main Idea](#main-idea)
- [Hardware & Software Environment](#hardware--software-environment)
- [Quickstart](#quickstart)
  - [0. ROCm and Ollama Setup](#0-rocm-and-ollama-setup)
  - [1. Pull Model Weights](#1-pull-model-weights)
  - [2. Prepare Dataset](#2-prepare-dataset)
  - [3. Run or Reproduce Benchmark](#3-run-or-reproduce-benchmark)
  - [4. Plot Results](#4-plot-results)
- [Results](#results)
- [Project Structure](#project-structure)
- [Acknowledgements](#acknowledgements)

## Main Idea

- **Environment & packaging:** Manage Python dependencies cleanly with `uv`.
- **Japanese evaluation:** Sample questions from [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) to measure Japanese language understanding and reasoning accuracy.
- **Thinking-mode comparison:** Compare accuracy, generation speed (`tokens/sec`), prompt processing speed, wall-clock latency, and AMD GPU VRAM trajectory with thinking enabled vs. disabled.
- **Backend comparison:** Run the same prompts/decoding on Ollama and on llama.cpp (HIP `llama-server`) and compare accuracy, speed, latency, and VRAM.

---

## Hardware & Software Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 6600 XT (8GB GDDR6, RDNA 2 / `gfx1032`) |
| **ROCm Override** | `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| **Inference Runtime** | Ollama / llama.cpp (`llama-server`, HIP build) |
| **Python Manager** | `uv` (Python 3.14; `pyproject.toml` requires `>=3.14`) |

---

## Quickstart

### 0. ROCm and Ollama Setup

Create and activate a virtual environment with `uv`:

```bash
uv venv -p 3.14
source .venv/bin/activate
uv pip install matplotlib numpy
```

*(For Python 3.14, make sure `matplotlib` and `numpy` wheels are available for your platform. They are declared as the `plotting` extra in `pyproject.toml` — `uv sync --extra plotting` works too — while the benchmark/dataset scripts themselves need only the standard library.)*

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

For **llama.cpp**, `run_benchmark.sh` exports `HSA_OVERRIDE_GFX_VERSION=10.3.0` by default when launching `llama-server` (the HIP build segfaults at graph init on `gfx1032` without it); set the variable yourself to override.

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

For **llama.cpp** runs, build the HIP `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and download the pinned GGUF files (`llama_models.json` records the exact Hugging Face repo/revision/SHA-256 per model):

```bash
hf download unsloth/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_K_M.gguf \
  --revision 5a3566e716d80f709ed7b79817eaf7733d2a1fce --local-dir models
hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf \
  --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models
sha256sum models/*.gguf   # must match the sha256 fields in llama_models.json
```

These GGUFs are text-only (the vision projector lives in separate `mmproj-*.gguf` files in the same repos and is not used here; the Ollama builds bundle vision). Context sizes are matched across backends:

| Model | Ollama `num_ctx` | llama.cpp `-c` |
| :--- | ---: | ---: |
| gemma3:4b | 4096 | 4096 |
| qwen3.5:9b | 8192 | 8192 |

*(Ollama's default ctx is 4096; the legacy qwen thinking run at that cap truncated 21/100 items inside the context limit and was superseded by the 8192 rerun — see Results.)*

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

To download JMMLU and build the frozen 100-question sample (`data/jmmlu_sample_qa_100_42.jsonl`, seed 42) in one step:

```bash
bash download_and_sample_jmmlu.sh
```

llama.cpp backend (managed server; GGUF paths/options come from `llama_models.json`):

```bash
bash run_benchmark.sh --backend llama.cpp \
  --llama-config llama_models.json \
  --llama-server-bin llama.cpp/build-hip/bin/llama-server \
  --dataset data/jmmlu_sample_qa_100_42.jsonl \
  --models "qwen3.5:9b:false" --limit 100
```

Notes: `--num-ctx N` sets Ollama's context size (default 4096; use 8192 for qwen — see the parity table above). Interrupted long runs can be resumed with `--resume`, which appends to the existing logs and skips completed items. Each summary/scoreboard row records the dataset SHA-256, backend version, model digest (Ollama) or GGUF SHA-256 (llama.cpp), and context size, so runs are comparable after the fact.

**Generated Outputs (`output/scores/`):**
- `<model>_<think>_results.jsonl`: Per-item predictions, correctness, extracted `<think>` reasoning, token counts, and latency.
- `<model>_<think>_vram.jsonl`: Chronological GPU VRAM samples (`MB`) across items.
- `<model>_<think>_summary.json`: Run-level summary metrics and dataset SHA-256 fingerprint.
- `scoreboard.jsonl`: Append-only cross-model comparison log (`output/scores/scoreboard.jsonl`).

---

### 4. Plot Results

Generate publication-style comparison figures in both **English (`*_en.png`)** and **Japanese (`*_ja.png`)**:

```bash
bash generate_plots.sh   # wraps scripts/generate_plots.py with the paths above

python scripts/build_results_table.py   # markdown table of scoreboard.jsonl -> stdout
```

**Generated Figures (`output/plots/`):**
- `head_to_head_en.png` / `head_to_head_ja.png`: 2×2 bar charts comparing Ollama vs llama.cpp on Accuracy, Decode/Prefill Speed, and Wall Time for the three head-to-head pairs (accuracy bars stack correct + incorrect = 100% per run; speed/wall-time are grouped bars; blue = Ollama, orange = llama.cpp; hatched = thinking ON).
- `thinking_effect_en.png` / `thinking_effect_ja.png`: Stacked-bar chart of accuracy OFF → ON for the Ollama models with both modes (each bar stacks correct + incorrect = 100%; hatched = thinking ON).
- `vram_timeline_en.png` / `vram_timeline_ja.png`: Item-by-item GPU VRAM usage trajectory (`MB`) for the head-to-head configs (colour = backend, pattern = thinking mode; median VRAM labelled at each line end).

---

## Results

Ollama vs llama.cpp head-to-head on the frozen JMMLU sample (n=100, seed 42), same prompts and decoding (temperature 0.0; 64 output tokens non-thinking, 4096 thinking; matched context sizes per the table in Quickstart step 1). The table below is generated from `output/scores/scoreboard.jsonl` by `scripts/build_results_table.py` (latest run per model/backend/thinking; earlier superseded runs remain in git history):

<!-- results-table:start -->
| Model | Backend | Think | Accuracy % | Gen tok/s | Prompt tok/s | Wall s | Peak VRAM MB | n |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemma3:4b | ollama | default | 52.0 | 104.5 | 971 | 17.5 | 4312 | 100 |
| gemma3:4b | llama.cpp | default | 55.0 | 73.7 | 151 | 148.9 | 4057 | 100 |
| llama3.2:3b | ollama | default | 47.0 | 163.0 | 1762 | 13.4 | 4046 | 100 |
| qwen3.5:9b | ollama | OFF | 74.0 | 63.7 | 484 | 34.1 | 7014 | 100 |
| qwen3.5:9b | ollama | ON | 77.0 | 35.1 | 503 | 4990.6 | 7050 | 100 |
| qwen3.5:9b | llama.cpp | OFF | 74.0 | 70.7 | 451 | 81.9 | 6571 | 100 |
| qwen3.5:9b | llama.cpp | ON | 80.0 | 39.2 | 489 | 4173.1 | 6811 | 100 |
| bonsai-2:9b | ollama | OFF | 62.0 | 93.1 | 519 | 31.9 | 4896 | 100 |
| bonsai-2:9b | ollama | ON | 78.0 | 47.6 | 481 | 3456.8 | 4938 | 100 |
| granite4.2:8b | ollama | OFF | 64.0 | 74.4 | 817 | 54.0 | 7162 | 100 |
| granite4.2:8b | ollama | ON | 26.0 | 40.8 | 773 | 2699.0 | 7263 | 100 |
<!-- results-table:end -->

![Head-to-head comparison (EN)](output/plots/head_to_head_en.png)

*Figure: Ollama (blue) vs llama.cpp (orange) bars per pair; accuracy bars stack correct + incorrect = 100% per run, while decode/prefill/wall-time are grouped bars (independent measurements, no stacked total); hatched bars = thinking ON. Wall time is log-scaled (lower is better).*

![Thinking effect (EN)](output/plots/thinking_effect_en.png)

*Figure: accuracy OFF → ON stacked bars (Ollama; correct + incorrect = 100% per bar, hatched = thinking ON). Thinking helps bonsai-2 (+16pt), is neutral for qwen3.5 (+3pt), and hurts granite4.2 (−38pt) on this sample.*

![VRAM timeline (EN)](output/plots/vram_timeline_en.png)

*Figure: GPU VRAM (MB) sampled after each of the 100 items; colour = backend, pattern = thinking mode (solid = ON, dashed = OFF, dotted = default); end labels = median VRAM. VRAM is essentially flat within each run — the model sets the level (gemma3: 4,041–4,312 MB; qwen3.5: 6,533–7,050 MB) — and llama.cpp used less than Ollama in every pair.*

**Findings**

- **No backend accuracy winner beyond noise:** llama.cpp is +3pts on gemma3 (55% vs 52%), tied on qwen without thinking (74% both), and +3pts on qwen with thinking (80% vs 77%) — well inside the ±~9pt noise of n=100.
- **llama.cpp decodes qwen slightly faster** (+11% non-thinking, +12% thinking tok/s) and used less peak VRAM in every paired run, but gemma3 prefill/wall time is far slower on llama.cpp (151 vs 971 prompt tok/s; 149s vs 18s total) — plausibly the `-fa off` workaround below, not proven here.
- **Thinking on qwen costs ~100× wall time** (83 min vs 34s on Ollama) for +3pts there and +6pts on llama.cpp. Even so, **18/100 (Ollama) and 15/100 (llama.cpp) items exhausted the 4096-token generation budget mid-thinking** and produced no final answer; reasoning separation itself worked on 100/100 items.

**Caveats**

- n=100 per configuration: treat accuracy differences under ~9pts as noise.
- The backends differ in chat templates and model packaging (Ollama blobs vs these GGUF files, both Q4_K_M class), so this is not a pure engines-only comparison.
- llama.cpp runs with flash-attention disabled (`-fa off` in `llama_models.json`), required on this GPU; that may affect its prefill/decode numbers.
- The legacy Ollama qwen thinking run used Ollama's default 4096 context and truncated 21/100 items at the context cap; it was superseded by the ctx-8192 rerun above (see git history).

**Reproduce the head-to-head** (after Quickstart steps 0–2):

```bash
bash run_benchmark.sh --backend ollama    --dataset data/jmmlu_sample_qa_100_42.jsonl --models "gemma3:4b"        --num-ctx 4096 --limit 100
bash run_benchmark.sh --backend llama.cpp --llama-config llama_models.json --llama-server-bin llama.cpp/build-hip/bin/llama-server --dataset data/jmmlu_sample_qa_100_42.jsonl --models "gemma3:4b" --limit 100
bash run_benchmark.sh --backend ollama    --dataset data/jmmlu_sample_qa_100_42.jsonl --models "qwen3.5:9b:false" --num-ctx 8192 --limit 100
bash run_benchmark.sh --backend llama.cpp --llama-config llama_models.json --llama-server-bin llama.cpp/build-hip/bin/llama-server --dataset data/jmmlu_sample_qa_100_42.jsonl --models "qwen3.5:9b:false" --limit 100
bash run_benchmark.sh --backend ollama    --dataset data/jmmlu_sample_qa_100_42.jsonl --models "qwen3.5:9b:true"  --num-ctx 8192 --limit 100
bash run_benchmark.sh --backend llama.cpp --llama-config llama_models.json --llama-server-bin llama.cpp/build-hip/bin/llama-server --dataset data/jmmlu_sample_qa_100_42.jsonl --models "qwen3.5:9b:true" --limit 100
bash generate_plots.sh
```

---

## Project Structure

```text
.
├── assets/
│   └── Screenshot-CLI.png
├── data/
│   ├── test_qa.jsonl
│   └── jmmlu_sample_qa_100_42.jsonl
├── output/
│   ├── scores/
│   │   └── scoreboard.jsonl
│   └── plots/
├── scripts/
│   ├── prepare_dataset.py
│   ├── benchmark_models.py
│   ├── generate_plots.py
│   ├── build_results_table.py
│   └── check_thinking_support.py
├── tests/
├── download_and_sample_jmmlu.sh
├── generate_plots.sh
├── run_benchmark.sh
├── llama_models.json
├── Makefile
├── LICENSE
├── pyproject.toml
├── README.md
└── README_ja.md
```

---

## Acknowledgements

- **JMMLU Dataset:** This project uses questions sampled from [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) by Kawahara Lab (Waseda University). The JMMLU dataset is distributed under **CC BY-NC-ND 4.0** (with non-commercial subjects licensed under CC BY-NC-ND 4.0 and the remaining subjects under CC BY-SA 4.0; commercial use is restricted to language model research and evaluation).
- **Ollama, llama.cpp & ROCm:** Local inference powered by [Ollama](https://ollama.com/) and [llama.cpp](https://github.com/ggml-org/llama.cpp) on AMD ROCm.