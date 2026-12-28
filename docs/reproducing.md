# Reproducing the results

## One command

```bash
./reproduce.sh
```

This creates `.venv`, installs the pinned dependencies from
`requirements.txt`, installs the package editable, downloads any
missing DMA day samples (streaming ~550–675 MB per day, keeping a
~4% vessel subsample in `data/`), runs the full test suite, and then
the advanced, v2, cross-day and v1.2 analyses in order, writing
`results/*.json` + `results/*.md` and `figures/*.png`.

Requirements: Python 3.11 or 3.12, network access for the DMA
download (free, no signup) and for pip. The synthetic prototype and
the test suite need no downloaded data.

## Step by step

```bash
make setup                 # venv + pinned deps + editable install
make download              # 2024-06-15 (summer, day A)
make download-day3         # 2024-09-15 (autumn, day C)
make download-day2         # 2024-12-15 (winter, day B)
make test                  # full pytest suite
make real                  # rules vs IsolationForest, day A
make advanced              # matched baselines, ablations, clustering
make v2                    # extended features, vessel-group CV
make cross-day             # A<->B generalisation, calibration, latency
make v12                   # sequence models, 3-day matrix, maps
```

The unified CLI wraps the same entry points:

```bash
marine-mobility info
marine-mobility download --date 2024-09-15 --modulus 25
marine-mobility demo --synthetic          # no-data demo
marine-mobility demo --out flagged.csv    # score the June sample
marine-mobility v12 --quick               # smoke run, smaller sizes
marine-mobility test
```

`notebooks/demo.ipynb` walks through the demo interactively (rules +
IsolationForest, an injected fault, and a flagged-segment map).

## Determinism and pinned versions

- Seed 42 throughout (splits, injection sites, model randomness,
  bootstrap); supervised-training injections use a distinct site
  seed from evaluation injections.
- `requirements.txt` pins numpy, scipy, scikit-learn, matplotlib and
  pytest to the exact versions used for the committed results; each
  results JSON records the Python/numpy/scikit-learn versions, the
  sample SHA-256, and the full config.
- Thread counts are capped at 2 in the analysis runners
  (`OMP_NUM_THREADS` etc.) so timings and fits are stable on small
  CPU quotas.
- Latency numbers are machine-specific (the machine is recorded in
  the results JSON); expect the ranking, not the absolute values, to
  reproduce.

## Docker

```bash
docker build -t marine-mobility-analytics .
docker run --rm marine-mobility-analytics                 # test suite
docker run --rm marine-mobility-analytics marine-mobility demo --synthetic
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" \
    -v "$PWD/figures:/app/figures" \
    marine-mobility-analytics python run_v12_analysis.py
```

AIS samples are never baked into the image (`data/` is git- and
docker-ignored); mount `data/` or download inside the container.

## Quality gates

```bash
make lint        # ruff
make typecheck   # mypy on the fully-typed modules
make coverage    # pytest with coverage on those modules
```

CI (`.github/workflows/ci.yml`) runs lint + typecheck, the test suite
on Python 3.11 and 3.12, the synthetic demo, and a Docker build.
