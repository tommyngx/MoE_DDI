# Common tasks. PYTHON defaults to the local venv if present.
PYTHON ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

.PHONY: help setup lint test check data data-check pack storage-status

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup:  ## create .venv and install the project with dev tools (+ RDKit for descriptors)
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,scaffold]"

lint:  ## ruff
	$(PYTHON) -m ruff check .

test:  ## pytest
	$(PYTHON) -m pytest

check: lint test  ## what CI runs

data:  ## raw CSVs -> clean leak-free tables ($$MOEDDI_DATA_DIR/standard)
	bash scripts/prepare_data.sh

data-check:  ## re-verify the clean tables have no leakage
	bash scripts/prepare_data.sh check

pack:  ## archives for Colab / the store (29 MB data + code)
	bash scripts/pack_standard.sh

storage-status:  ## sizes of the heavy folders and store manifests (set STORE=...)
	bash scripts/sync_store.sh status
