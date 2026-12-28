.PHONY: setup test advanced real reproduce
setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
test:
	.venv/bin/python -m pytest -q
advanced:
	.venv/bin/python run_advanced_analysis.py
real:
	.venv/bin/python run_real_analysis.py
reproduce: test advanced
