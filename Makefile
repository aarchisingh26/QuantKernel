PYTHON_BIN ?= python3.12
VENV := $(CURDIR)/.venv
PY := $(VENV)/bin/python
CMAKE := $(VENV)/bin/cmake
CTEST := $(VENV)/bin/ctest
ENGINE := cpp-engine
export PATH := $(VENV)/bin:$(PATH)

.PHONY: setup cpp-build cpp-test cpp-ubsan cpp-asan tidy bench py-test lint golden bump-study test clean lock

setup:
	$(PYTHON_BIN) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements-dev.txt
	$(VENV)/bin/pip install -e "reference[validation]"

cpp-build:
	cd $(ENGINE) && $(CMAKE) --preset release && $(CMAKE) --build --preset release

cpp-test: cpp-build
	cd $(ENGINE) && $(CTEST) --preset release

cpp-ubsan:
	cd $(ENGINE) && $(CMAKE) --preset ubsan && $(CMAKE) --build --preset ubsan && $(CTEST) --preset ubsan

cpp-asan:
	cd $(ENGINE) && $(CMAKE) --preset sanitize && $(CMAKE) --build --preset sanitize && $(CTEST) --preset sanitize

SYSROOT_FLAG := $(if $(filter Darwin,$(shell uname -s)),--extra-arg=-isysroot$(shell xcrun --show-sdk-path 2>/dev/null),)

tidy: cpp-build
	cd $(ENGINE) && $(VENV)/bin/clang-tidy -p build/release $(SYSROOT_FLAG) src/*/*.cpp

bench: cpp-build
	$(ENGINE)/build/release/quantkernel_benchmarks

py-test:
	cd reference && $(VENV)/bin/pytest

lint:
	$(VENV)/bin/ruff check reference scripts notebooks
	$(VENV)/bin/ruff format --check reference scripts

golden:
	$(PY) scripts/generate_quantlib_reference.py

bump-study: cpp-build
	$(ENGINE)/build/release/qk_greeks_bump_study > docs/validation/greeks_bump_study.csv

test: cpp-test py-test

clean:
	rm -rf $(ENGINE)/build

lock:
	$(VENV)/bin/pip freeze --exclude-editable > requirements-dev.txt
