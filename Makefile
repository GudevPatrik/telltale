.PHONY: setup lint test extract train serve smoke

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -e ".[server,dev]"

lint:
	ruff check src tests scripts tools

test:
	pytest

smoke:            ## train on synthetic data end-to-end (no API key needed)
	python scripts/make_synthetic.py --out data/synthetic
	telltale train data/synthetic/manifest.csv --config configs/train.yaml --out runs/smoke

extract:
	telltale extract data/raw --out data/processed --config configs/default.yaml

train:
	telltale train data/processed/manifest.csv --config configs/train.yaml --out runs/latest

serve:
	telltale serve --port 8080
