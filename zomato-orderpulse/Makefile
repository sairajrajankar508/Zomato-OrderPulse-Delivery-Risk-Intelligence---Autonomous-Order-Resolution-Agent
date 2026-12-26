PY ?= python

.PHONY: setup data train index eval serve test lint all docker

setup:
	$(PY) -m pip install -e ".[dev,llm]"

data:
	$(PY) -m orderpulse download
	$(PY) -m orderpulse data

train: ; $(PY) -m orderpulse train
index: ; $(PY) -m orderpulse index
eval: ; $(PY) -m orderpulse eval && $(PY) -m orderpulse report
serve: ; $(PY) -m orderpulse serve
test: ; $(PY) -m pytest -q --cov=orderpulse

lint:
	ruff check . && ruff format --check . && mypy --strict orderpulse/

all: data train index eval serve
