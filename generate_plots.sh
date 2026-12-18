#!/usr/bin/env bash
set -euo pipefail

python scripts/generate_plots.py --scoreboard output/scores/scoreboard.jsonl --out-dir output/plots --include-spider
