#!/usr/bin/env bash
# One-command reproduction: pinned deps -> install -> tests ->
# advanced -> v2 -> cross-day -> v1.2 sequence/third-day (figures included).
# Uses the cached AIS sample in data/ if present; otherwise downloads it
# (streams the ~675 MB DMA daily archive, keeps a ~4% vessel subsample).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt
.venv/bin/pip install -q -e . --no-deps
if [ ! -f data/aisdk-2024-06-15-sample-mod25.csv ]; then
  .venv/bin/python download_ais_sample.py --date 2024-06-15 --modulus 25
fi
if [ ! -f data/aisdk-2024-12-15-sample-mod25.csv ]; then
  .venv/bin/python download_ais_sample.py --date 2024-12-15 --modulus 25
fi
if [ ! -f data/aisdk-2024-09-15-sample-mod25.csv ]; then
  .venv/bin/python download_ais_sample.py --date 2024-09-15 --modulus 25
fi
.venv/bin/python -m pytest -q
.venv/bin/python run_advanced_analysis.py
.venv/bin/python run_v2_analysis.py
.venv/bin/python run_cross_day_analysis.py
.venv/bin/python run_v12_analysis.py
