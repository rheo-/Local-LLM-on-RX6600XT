# Local-LLM-on-RX6600XT

[English](README.md) | [日本語](README_ja.md)

コンシューマー向けの AMD GPU **Radeon RX6600XT** (8GB GDDR6, RDNA 2 / `gfx1032`)上でローカルLLMを動作してみた。日本語理解性能および推論速度を、**JMMLU** データセットを用いて検証した。推論時の **思考モード（`think=true`）** と **非思考モード（`think=false`）** の違いを比較した。

## 主なコンセプト

- **`uv` による環境管理:** Python 仮想環境とパッケージ管理を `uv` で高速・再現可能に構築する。
- **日本語能力の評価:** [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) からサンプリングした4択問題で正解率を測定する。
- **思考モードの比較:** `think=true` と `think=false` を切り替え、正解率・生成速度（`tokens/sec`）・プロンプト処理速度・総経過時間・GPU VRAM 使用量推移を比較する。

---

## ハードウェア・ソフトウェア環境

| 項目 | 仕様 |
| :--- | :--- |
| **GPU** | AMD Radeon RX6600XT (8GB GDDR6, RDNA 2 / `gfx1032`) |
| **ROCm オーバーライド** | `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| **推論ランタイム** | Ollama |
| **Python 環境管理** | `uv` (Python 3.12+) |

---

## クイックスタート

### 0. ROCm と Ollama のセットアップ

`uv` で仮想環境を作成・有効化する:

```bash
uv venv -p 3.14
source .venv/bin/activate
uv pip install matplotlib numpy
```

*(Python 3.14 を使用する場合は、お使いの環境で `matplotlib` と `numpy` のビルド済みパッケージが利用可能か確認してください。)*

ROCm と `rocm-smi` をインストールする:

```bash
sudo apt update && sudo apt install -y rocm rocm-smi
```

ユーザーに GPU アクセス権限を付与して再起動する:

```bash
sudo usermod -a -G render,video "$USER"
sudo reboot
```

GPU が認識されているか確認する:

```bash
rocminfo | grep -i "gfx"
rocm-smi
```

Ollama をインストールする:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama -v
```

RX 6600 XT（`gfx1032`）は ROCm の公式サポート対象外のため、`HSA_OVERRIDE_GFX_VERSION=10.3.0` を指定する必要がある。バックグラウンドの Ollama サービスに永続設定する場合は以下を実行する:

```bash
sudo systemctl edit ollama.service
```

以下を追記して保存し、Ollama を再起動する:

```ini
[Service]
Environment="HSA_OVERRIDE_GFX_VERSION=10.3.0"
```

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

CLI から手動で動作確認する場合は以下のように実行する:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 ollama run gemma3:4b
```

モデルのダウンロード完了後、CLI 上で対話できる:

![screenshot-of-the-cli](assets/Screenshot-CLI.png)

---

### 1. モデル重みのダウンロード

ベンチマーク対象のモデルを事前にプルする（8GB VRAM に収まる量子化モデルを推奨）:

```bash
ollama pull gemma3:4b
ollama pull granite4.2:8b
ollama pull qwen3.5:9b
ollama pull bonsai-2:9b
```

*(任意)* Ollama の `/api/show` エンドポイントから各モデルの思考モード対応状況を確認できる:

```bash
python scripts/check_thinking_support.py
```

---

### 2. データセットの準備

最初は少数のテストデータ（`data/test_qa.jsonl`）で動作確認を行い、本番測定では `nlp-waseda/JMMLU` からサンプリングしたデータセットを作成する:

```bash
python scripts/prepare_dataset.py \
  --zip-path data/jmmlu_raw/JMMLU.zip \
  --extract-dir data/jmmlu_raw/extracted \
  --output data/jmmlu_sample_qa.jsonl \
  --limit 100 \
  --seed 42
```

JSONL の各行は以下の形式です:

```json
{"id": "abstract_algebra_42", "subject": "abstract_algebra", "prompt": "...", "answer": "A"}
```

---

### 3. ベンチマークの実行・再現

`モデル名:思考設定`（`true` / `false`、省略時はモデル既定値）をカンマ区切りで指定して実行する:

```bash
bash run_benchmark.sh \
  --dataset data/jmmlu_sample_qa.jsonl \
  --models "granite4.2:8b:true,granite4.2:8b:false,qwen3.5:9b:true,qwen3.5:9b:false,bonsai-2:9b:true,bonsai-2:9b:false" \
  --limit 100
```

データセット取得から一括で実行する場合は `main.sh` を使用する:

```bash
bash main.sh
```

**出力ファイル（`output/`）:**
- `<model>_<think>_results.jsonl`: 問題ごとの予測結果・正誤・`<think>` 推論内容・トークン数・処理時間
- `<model>_<think>_vram.jsonl`: 問題ごとの GPU VRAM 使用量（`MB`）の時系列ログ
- `<model>_<think>_summary.json`: 実行単位の集計サマリーおよびデータセットの SHA-256 ハッシュ
- `scoreboard.jsonl`: 全モデル・全設定の比較用追記ログ

---

### 4. 結果の可視化（プロット作成）

`scoreboard.jsonl` と VRAM ログから、英語版（`*_en.png`）および日本語版（`*_ja.png`）のグラフを一括生成する:

```bash
python scripts/plot_results.py \
  --scoreboard output/scoreboard.jsonl \
  --out-dir output/plots \
  --include-spider
```

**出力されるグラフ（`output/plots/`）:**
- `metrics_comparison_panel_en.png` / `metrics_comparison_panel_ja.png`: 正解率（%）・平均生成速度（`tok/s`）・平均プロンプト処理速度（`tok/s`）・合計経過時間（秒）の 4 パネル比較棒グラフ
- `vram_timeline_en.png` / `vram_timeline_ja.png`: 評価アイテムごとの GPU VRAM 使用量推移（`MB`）
- `metrics_spider_normalized_en.png` / `metrics_spider_normalized_ja.png`: 4 指標の正規化レーダーチャート（`1.0` = 今回最高値、経過時間は短いほど外側）

---

## ディレクトリ構成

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

## 謝辞・ライセンス

- **JMMLU データセット:** 本リポジトリの評価データには、早稲田大学 河原研究室による [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) を使用しています。同データセットは **CC BY-NC-ND 4.0** ライセンスのもとで公開されています（一部科目は CC BY-SA 4.0、商用利用は言語モデルの研究・評価目的に限られます）。
- **Ollama & ROCm:** ローカル推論には [Ollama](https://ollama.com/) および AMD ROCm を使用しています。