#!/usr/bin/env bash
# One-command reproduction: pinned deps -> tests -> advanced analysis.
# Uses the cached AIS sample in data/ if present; otherwise downloads it
# (streams the ~675 MB DMA daily archive, keeps a ~4% vessel subsample).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt
if ! ls data/aisdk-*-sample-*.csv >/dev/null 2>&1; then
  .venv/bin/python download_ais_sample.py --date 2024-06-15 --modulus 25
fi
.venv/bin/python -m pytest -q
.venv/bin/python run_advanced_analysis.py
