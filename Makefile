# Reproducibility Makefile. `make reproduce` is the one-command path
# (venv + pinned deps + tests + advanced + v2); each stage is also a
# separate target. Data download is explicit (streams ~675 MB).
PY := .venv/bin/python
.PHONY: setup install test lint typecheck coverage download download-day2 download-day3 real advanced v2 cross-day v12 demo docker figures reproduce clean
setup:
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt
	$(PY) -m pip install -q -e . --no-deps
install: setup
test:
	$(PY) -m pytest -q
lint:
	.venv/bin/ruff check . --exclude .venv
typecheck:
	.venv/bin/mypy trajectory_features.py stats_tests.py cli.py calibration.py latency.py sequence_models.py demo.py
coverage:
	$(PY) -m pytest -q --cov=trajectory_features --cov=stats_tests --cov=cli --cov=calibration --cov=latency --cov=sequence_models --cov=demo --cov-report=term-missing
download:
	$(PY) download_ais_sample.py --date 2024-06-15 --modulus 25
download-day2:
	$(PY) download_ais_sample.py --date 2024-12-15 --modulus 25
download-day3:
	$(PY) download_ais_sample.py --date 2024-09-15 --modulus 25
real:
	$(PY) run_real_analysis.py
advanced:
	$(PY) run_advanced_analysis.py
v2:
	$(PY) run_v2_analysis.py
cross-day:
	$(PY) run_cross_day_analysis.py
v12:
	$(PY) run_v12_analysis.py
demo:
	$(PY) -m cli demo --synthetic
docker:
	docker build -t marine-mobility-analytics .
	docker run --rm marine-mobility-analytics
figures: v2
reproduce: test advanced v2 cross-day v12
clean:
	rm -rf .pytest_cache __pycache__ tests/__pycache__ *.egg-info build dist
