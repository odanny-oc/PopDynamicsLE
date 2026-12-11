PYTHON ?= python3.14
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python

.PHONY: setup notebook

setup: $(VENV)/.setup

$(VENV)/.setup: requirements.txt code/pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -r requirements.txt
	$(VENV_PYTHON) -m pip install -e ./code
	touch $@

DIR ?= code/simulations

notebook: setup
	cd "$(DIR)" && "$(abspath $(VENV_PYTHON))" -m jupyter lab .
