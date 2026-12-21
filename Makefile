.PHONY: install data test lint kpis train all

install:
	pip install -e ".[dev]"

data:
	bash scripts/download_data.sh

test:
	pytest -q

lint:
	ruff check src tests

kpis:
	readmit kpis --data data/diabetic_data.csv

train:
	readmit train --data data/diabetic_data.csv --out reports

all: kpis train
