# Local-LLM-on-RX6600XT

[English](README.md) | [日本語](README_ja.md)

コンシューマー向けの AMD GPU **Radeon RX6600XT** (8GB GDDR6, RDNA 2 / `gfx1032`)上でローカルLLMを動作してみた。日本語理解性能および推論速度を、**JMMLU** データセットを用いて検証した。推論時の **思考モード（`think=true`）** と **非思考モード（`think=false`）** の違いを比較し、さらに **llama.cpp** との比較（ヘッド・トゥ・ヘッド）も行った。[結果はこちら](#結果)。

## 目次

- [主なコンセプト](#主なコンセプト)
- [ハードウェア・ソフトウェア環境](#ハードウェアソフトウェア環境)
- [クイックスタート](#クイックスタート)
  - [0. ROCm と Ollama のセットアップ](#0-rocm-と-ollama-のセットアップ)
  - [1. モデル重みのダウンロード](#1-モデル重みのダウンロード)
  - [2. データセットの準備](#2-データセットの準備)
  - [3. ベンチマークの実行・再現](#3-ベンチマークの実行再現)
  - [4. 結果の可視化（プロット作成）](#4-結果の可視化プロット作成)
- [結果](#結果)
- [ディレクトリ構成](#ディレクトリ構成)
- [謝辞・ライセンス](#謝辞ライセンス)

## 主なコンセプト

- **`uv` による環境管理:** Python 仮想環境とパッケージ管理を `uv` で高速・再現可能に構築する。
- **日本語能力の評価:** [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) からサンプリングした4択問題で正解率を測定する。
- **思考モードの比較:** `think=true` と `think=false` を切り替え、正解率・生成速度（`tokens/sec`）・プロンプト処理速度・総経過時間・GPU VRAM 使用量推移を比較する。
- **バックエンド比較:** 同じプロンプト・デコーディング条件で Ollama と llama.cpp（HIP 版 `llama-server`）を実行し、正解率・速度・経過時間・VRAM を比較する。

---

## ハードウェア・ソフトウェア環境

| 項目 | 仕様 |
| :--- | :--- |
| **GPU** | AMD Radeon RX6600XT (8GB GDDR6, RDNA 2 / `gfx1032`) |
| **ROCm オーバーライド** | `HSA_OVERRIDE_GFX_VERSION=10.3.0` |
| **推論ランタイム** | Ollama / llama.cpp（`llama-server`、HIP ビルド） |
| **Python 環境管理** | `uv`（Python 3.14、`pyproject.toml` では `>=3.14`） |

---

## クイックスタート

### 0. ROCm と Ollama のセットアップ

`uv` で仮想環境を作成・有効化する:

```bash
uv venv -p 3.14
source .venv/bin/activate
uv pip install matplotlib numpy
```

*(Python 3.14 を使用する場合は、お使いの環境で `matplotlib` と `numpy` のビルド済みパッケージが利用可能か確認してください。これらは `pyproject.toml` の `plotting` extra として宣言されており、`uv sync --extra plotting` でも導入できます。ベンチマーク・データセット用スクリプト自体は標準ライブラリのみを使用します。)*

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

**llama.cpp** の場合は、`run_benchmark.sh` が `llama-server` 起動時に `HSA_OVERRIDE_GFX_VERSION=10.3.0` をデフォルトで設定します（HIP ビルドはこの設定がないと `gfx1032` 上でグラフ初期化時にセグフォします）。上書きする場合は環境変数を自前で設定してください。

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

**llama.cpp** 実行用の場合は、HIP 版 `llama-server` をビルドし、ピン留めされた GGUF ファイルをダウンロードします（`llama_models.json` にモデルごとの Hugging Face リポジトリ・リビジョン・SHA-256 を記録しています）:

```bash
hf download unsloth/gemma-3-4b-it-GGUF gemma-3-4b-it-Q4_K_M.gguf \
  --revision 5a3566e716d80f709ed7b79817eaf7733d2a1fce --local-dir models
hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf \
  --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models
sha256sum models/*.gguf   # llama_models.json の sha256 フィールドと一致すること
```

これらの GGUF はテキスト専用です（視覚プロジェクタは同じリポジトリ内の別ファイル `mmproj-*.gguf` であり本評価では未使用。Ollama 版は視覚機能を内包しています）。コンテキストサイズはバックエンド間で揃えています:

| モデル | Ollama `num_ctx` | llama.cpp `-c` |
| :--- | ---: | ---: |
| gemma3:4b | 4096 | 4096 |
| qwen3.5:9b | 8192 | 8192 |

*（Ollama のデフォルト ctx は 4096 です。旧 qwen 思考モード実行はその上限で 100 問中 21 問がコンテキスト内で切り捨てられたため、8192 での再実行に置き換えました。結果の項を参照。）*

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

JMMLU のダウンロードから固定 100 問サンプル（`data/jmmlu_sample_qa_100_42.jsonl`、シード 42）の作成までを一括で行うには:

```bash
bash download_and_sample_jmmlu.sh
```

llama.cpp バックエンド（サーバ管理付き。GGUF パス・オプションは `llama_models.json` から取得）:

```bash
bash run_benchmark.sh --backend llama.cpp \
  --llama-config llama_models.json \
  --llama-server-bin llama.cpp/build-hip/bin/llama-server \
  --dataset data/jmmlu_sample_qa_100_42.jsonl \
  --models "qwen3.5:9b:false" --limit 100
```

補足: `--num-ctx N` で Ollama のコンテキストサイズを指定します（デフォルト 4096、qwen では 8192 を使用。上表参照）。長時間実行が中断した場合は `--resume` で既存ログに追記しながら完了済みアイテムをスキップして再開できます。各サマリー・スコアボード行にはデータセットの SHA-256、バックエンドのバージョン、モデルダイジェスト（Ollama）または GGUF の SHA-256（llama.cpp）、コンテキストサイズが記録され、事後比較が可能です。

**出力ファイル（`output/scores/`）:**
- `<model>_<think>_results.jsonl`: 問題ごとの予測結果・正誤・`<think>` 推論内容・トークン数・処理時間
- `<model>_<think>_vram.jsonl`: 問題ごとの GPU VRAM 使用量（`MB`）の時系列ログ
- `<model>_<think>_summary.json`: 実行単位の集計サマリーおよびデータセットの SHA-256 ハッシュ
- `scoreboard.jsonl`: 全モデル・全設定の比較用追記ログ（`output/scores/scoreboard.jsonl`）

---

### 4. 結果の可視化（プロット作成）

`scoreboard.jsonl` と VRAM ログから、英語版（`*_en.png`）および日本語版（`*_ja.png`）のグラフを一括生成する:

```bash
bash generate_plots.sh   # 上記パスで scripts/generate_plots.py をラップ

python scripts/build_results_table.py   # scoreboard.jsonl の Markdown 表を標準出力へ
```

**出力されるグラフ（`output/plots/`）:**
- `head_to_head_en.png` / `head_to_head_ja.png`: Ollama と llama.cpp を正解率・デコード/プリフィル速度・総時間で比較する 2×2 バーチャート（正解率バーは実行ごとに正解+不正解=100%を積み上げ、速度/総時間はグループバー。青 = Ollama、オレンジ = llama.cpp、ハッチ = 思考ON）
- `thinking_effect_en.png` / `thinking_effect_ja.png`: 両モードを持つ Ollama モデルの正解率（思考OFF→ON）積み上げバーチャート（各バー正解+不正解=100%、ハッチ = 思考ON）
- `vram_timeline_en.png` / `vram_timeline_ja.png`: ヘッド・トゥ・ヘッド設定の評価アイテムごとの GPU VRAM 使用量推移（`MB`。色 = バックエンド、パターン = 思考モード、末尾に中央値ラベル）

---

## 結果

固定 JMMLU サンプル（n=100、シード 42）における Ollama と llama.cpp の比較。プロンプトとデコーディング条件は同一（温度 0.0、非思考時 64 トークン・思考時 4096 トークン、コンテキストサイズはクイックスタート 1 の表のとおり統一）。以下の表は `scripts/build_results_table.py` が `output/scores/scoreboard.jsonl` から生成したもので、置き換えられた旧実行は Git 履歴に残ります（モデル・バックエンド・思考設定ごとの最新実行のみ表示）:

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

![ヘッド・トゥ・ヘッド比較（日本語版）](output/plots/head_to_head_ja.png)

*図: ペアごとの Ollama（青）と llama.cpp（オレンジ）のバー。正解率バーは実行ごとに正解+不正解=100%を積み上げ、デコード/プリフィル/総時間はグループバー（独立測定のため合計なし）。ハッチ = 思考ON。総時間は対数軸（低いほど良い）。*

![思考モードの効果（日本語版）](output/plots/thinking_effect_ja.png)

*図: 正解率の思考OFF→ON積み上げバー（Ollama。各バー正解+不正解=100%、ハッチ = 思考ON）。思考により bonsai-2 は +16pt、qwen3.5 は +3pt、granite4.2 は −38pt（このサンプルにおける結果）です。*

![VRAM使用量の推移（日本語版）](output/plots/vram_timeline_ja.png)

*図: 100アイテムごとにサンプリングしたGPU VRAM（MB）。色 = バックエンド、パターン = 思考モード（実線 = ON、破線 = OFF、点線 = デフォルト）、末尾ラベル = 中央値。各実行内ではほぼ一定で、レベルはモデルで決まります（gemma3: 4,041–4,312 MB、qwen3.5: 6,533–7,050 MB）。すべてのペアで llama.cpp の方が Ollama より低くなりました。*

**所見**

- **バックエンド間の正解率差はノイズの範囲内:** llama.cpp は gemma3 で +3pt（55% 対 52%）、qwen 非思考で同点（両者 74%）、qwen 思考時で +3pt（80% 対 77%）。いずれも n=100 のノイズ（±約9pt）の中です。
- **llama.cpp は qwen のデコードがやや高速**（非思考 +11%、思考時 +12%）で、すべてのペアでピーク VRAM が低い一方、gemma3 のプリフィル／総時間は大きく遅れています（プロンプト処理 151 対 971 tok/s、合計 149 秒 対 18 秒）。要因としては後述の `-fa off` が考えられますが、本実験で証明されたものではありません。
- **qwen の思考モードは総時間 約100倍**（Ollama で 83 分 対 34 秒）で +3pt、llama.cpp で +6pt。なお **100 問中 18 問（Ollama）・15 問（llama.cpp）が思考途中で 4096 トークンの生成上限に達し**、最終回答が得られていません。推論内容の分離自体は両バックエンドとも 100/100 問で正常に動作しました。

**留意点**

- 1 設定あたり n=100 のため、約9pt 未満の正解率差はノイズとして扱ってください。
- バックエンド間でチャットテンプレートやモデルパッケージ形式（Ollama blob とこれらの GGUF、いずれも Q4_K_M 級）が異なるため、純粋なエンジン同士の比較ではありません。
- llama.cpp はこの GPU 上で必須のため flash-attention を無効化（`llama_models.json` の `-fa off`）して実行しています。これがプリフィル／デコード数値に影響している可能性があります。
- 旧 Ollama qwen 思考実行はデフォルトの 4096 コンテキストを使用し、100 問中 21 問がコンテキスト上限で切り捨てられました。上記の ctx 8192 再実行に置き換えられています（Git 履歴参照）。

**ヘッド・トゥ・ヘッドの再現**（クイックスタート 0〜2 の後）:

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

## ディレクトリ構成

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

## 謝辞・ライセンス

- **JMMLU データセット:** 本リポジトリの評価データには、早稲田大学 河原研究室による [`nlp-waseda/JMMLU`](https://huggingface.co/datasets/nlp-waseda/JMMLU) を使用しています。同データセットは **CC BY-NC-ND 4.0** ライセンスのもとで公開されています（一部科目は CC BY-SA 4.0、商用利用は言語モデルの研究・評価目的に限られます）。
- **Ollama・llama.cpp・ROCm:** ローカル推論には [Ollama](https://ollama.com/) と [llama.cpp](https://github.com/ggml-org/llama.cpp)、および AMD ROCm を使用しています。