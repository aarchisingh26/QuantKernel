PYTHON_BIN ?= python3.12
VENV := $(CURDIR)/.venv
PY := $(VENV)/bin/python
CMAKE := $(VENV)/bin/cmake
CTEST := $(VENV)/bin/ctest
ENGINE := cpp-engine
export PATH := $(VENV)/bin:$(PATH)

.PHONY: setup cpp-build cpp-test cpp-ubsan cpp-asan tidy bench bench-record py-test lint golden bump-study test clean lock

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

BENCH_OUT ?= docs/benchmarks/pricing_$(shell uname -s | tr A-Z a-z)_$(shell uname -m).json

bench-record: cpp-build
	$(ENGINE)/build/release/quantkernel_benchmarks \
		--benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_time=0.2s \
		--benchmark_context="compiler=$$($(CXX) --version | head -1 | tr -d ','),flags=-O3 -DNDEBUG C++20 (CMake Release preset),cpu=$$(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)" \
		--benchmark_out_format=json --benchmark_out=$(BENCH_OUT)
	$(VENV)/bin/python -c "import json, platform, sys; p = sys.argv[1]; d = json.load(open(p)); d['context'].pop('host_name', None); d['context']['os'] = platform.platform(); open(p, 'w').write(json.dumps(d, indent=1) + '\\n')" $(BENCH_OUT)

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
