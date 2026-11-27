# Local-LLM-on-RX6600XT

## Main idea

- Use `uv` for environment and package management

## Setup

Virutal environment:

```bash
uv venv -p=3.14
source .venv/bin/activate
```

Update and install ROCm and rocm-smi:

```bash
sudo apt update && sudo apt install -y rocm
sudo apt install rocm-smi
```

Grant GPU access and reboot:

```bash
sudo usermod -a -G render,video $USER
sudo reboot
```

Check:

```bash
rocminfo
rocm-smi
```

Install Ollama:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama -v
```

RX 6600 XT is not officially supported by ROCm, so we need to override the version:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 ollama run gemma3:4b
```

After the model is downloaded, we can chat with it in the CLI:
![screenshot-of-the-cli](assets/Screenshot-CLI.png)

## Dataset

At first, we test with a small dataset, then build a sample dataset from `nlp-waseda/JMMLU`.

## Reproduce Benchmark

```bash
bash main.sh
```