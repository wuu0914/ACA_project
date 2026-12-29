ROOT := $(CURDIR)
RISCV := $(ROOT)/deps/tools/riscv
WALLY := $(ROOT)/deps/sources/cvw
HOST_PREFIX ?= /usr
HOST_LIBDIR ?= $(HOST_PREFIX)/lib/x86_64-linux-gnu
# The pinned Spike configure script requires the legacy Boost.System library for Asio.
SPIKE_ASIO := $(if $(wildcard $(HOST_LIBDIR)/libboost_system.so),,--without-boost-asio)
IMAGENET_ROOT ?= $(ROOT)/models/dataset/imagenet
IMAGENET_LIMIT ?= 50000
JOBS ?= 8
VERSION ?= b0
CVW_HOST_BIN ?= $(wildcard $(ROOT)/deps/tools/cvw-host/bin)
CVW_BUILD_DIR ?= $(ROOT)/build
CVW_SYNTH_SETUP ?= $(WALLY)/synthDC
FREQ ?= 450

LITERT_PYTHON := envs/litert/.venv/bin/python
PYTORCH_PYTHON := envs/pytorch/.venv/bin/python
BENCHMARK := build/benchmark
IMAGENET := $(BENCHMARK)/imagenet

export PATH := $(ROOT)/scripts:$(WALLY)/bin:$(if $(CVW_HOST_BIN),$(CVW_HOST_BIN):)$(RISCV)/bin:$(HOST_PREFIX)/bin:$(PATH)
export LD_LIBRARY_PATH := $(HOST_LIBDIR):$(LD_LIBRARY_PATH)
export PYTHONDONTWRITEBYTECODE := 1
UV_CACHE_DIR ?= $(ROOT)/deps/.work/uv-cache
export UV_CACHE_DIR
export RISCV WALLY CVW_HOST_BIN
export CVW_BUILD_DIR CVW_SYNTH_SETUP FREQ
export HOST_BUILD_DIR := $(ROOT)/build/host
export IMAGENET_ROOT IMAGENET_ARCHIVE IMAGENET_LABELS IMAGENET_SYNSETS MODEL_ARCHIVE

VERSIONS := b0 b1 b2 b3 b4
SPIKE_TARGETS := $(addprefix spike-,$(VERSIONS))

.PHONY: help setup check-host check-uv deps dataset check-dataset fetch-toolchain fetch-spike fetch-model \
	fetch-tflite-reference fetch-cvw build-spike build-cvw-gcc envs env-pytorch env-litert \
	check-litert check-pytorch check-spike check-cvw-source check-cvw-host check-cvw cvw-smoke \
	test test-full test-examples test-models test-models-imagenet test-kernels test-all-kernels \
	test-c-models test-all-c-models test-c-models-imagenet test-isa test-rtl-isa \
	build-cvw prepare-rtl cvw cvw-all vcs dc rtlarch spike-all $(SPIKE_TARGETS)

help:
	@echo "Setup:       setup deps fetch-toolchain fetch-spike fetch-model fetch-tflite-reference fetch-cvw build-spike build-cvw-gcc envs env-pytorch env-litert"
	@echo "Checks:      check-host check-uv check-litert check-pytorch check-spike check-cvw-source check-cvw-host check-cvw"
	@echo "Dataset:     dataset check-dataset test-models-imagenet test-c-models-imagenet"
	@echo "Validation:  test test-full test-models test-kernels test-all-kernels test-c-models test-all-c-models"
	@echo "Spike:       spike-b0 spike-b1 spike-b2 spike-b3 spike-b4 spike-all test-isa"
	@echo "CV-Wally:    build-cvw prepare-rtl cvw cvw-all test-rtl-isa cvw-smoke test-examples"
	@echo "Synopsys:    vcs dc rtlarch (VERSION=b4 FREQ=450)"
	@echo "See README.md for target options and prerequisites."

# Complete environment. The individual targets below can also be run separately.
setup: check-host check-cvw-host check-uv deps envs build-spike build-cvw-gcc

check-host:
	@command -v dtc >/dev/null || { echo "error: install device-tree-compiler"; exit 1; }
	@test -f "$(HOST_PREFIX)/include/boost/regex.hpp" || { echo "error: install libboost-regex-dev"; exit 1; }
	@test -f "$(HOST_PREFIX)/include/boost/system/error_code.hpp" || { echo "error: install Boost.System headers"; exit 1; }

check-uv:
	@command -v uv >/dev/null || { echo "error: install uv and add it to PATH"; exit 1; }

deps: fetch-toolchain fetch-spike fetch-model fetch-tflite-reference fetch-cvw

dataset:
	$(LITERT_PYTHON) scripts/prepare_imagenet.py

check-dataset:
	$(LITERT_PYTHON) scripts/prepare_imagenet.py --check

fetch-toolchain:
	scripts/fetch-deps.sh toolchain

fetch-spike:
	scripts/fetch-deps.sh spike

fetch-model:
	scripts/fetch-deps.sh model

fetch-tflite-reference:
	scripts/fetch-deps.sh tflite-reference

fetch-cvw:
	scripts/fetch-deps.sh cvw

build-spike: check-host fetch-toolchain fetch-spike
	mkdir -p deps/.work/spike-build
	cd deps/.work/spike-build && \
		CFLAGS="-Wno-error" CXXFLAGS="-Wno-error" \
		../../sources/spike/configure \
		--prefix="$(RISCV)" \
		--with-boost="$(HOST_PREFIX)" \
		--with-boost-libdir="$(HOST_LIBDIR)" $(SPIKE_ASIO)
	$(MAKE) -C deps/.work/spike-build -j$(JOBS)
	$(MAKE) -C deps/.work/spike-build install

build-cvw-gcc: fetch-toolchain
	JOBS="$(JOBS)" scripts/fetch-deps.sh build-cvw-gcc

envs: check-uv env-pytorch env-litert

env-pytorch:
	uv sync --project envs/pytorch

env-litert:
	uv sync --project envs/litert

check-litert:
	scripts/fetch-deps.sh --check model
	test -x envs/litert/.venv/bin/python

check-pytorch: check-litert
	test -x envs/pytorch/.venv/bin/python

check-spike: check-litert
	scripts/fetch-deps.sh --check toolchain
	scripts/fetch-deps.sh --check spike
	command -v riscv64-unknown-elf-gcc
	command -v spike

check-cvw-host:
	@command -v verilator >/dev/null || { echo "error: install Verilator 5.021 or newer"; exit 1; }
	@verilator --version

check-cvw-source:
	scripts/fetch-deps.sh --check cvw

check-cvw: check-cvw-source
	scripts/fetch-deps.sh --check toolchain
	command -v riscv64-unknown-elf-gcc
	command -v elf2hex

cvw-smoke: check-cvw check-cvw-host check-litert
	scripts/run_cvw.sh smoke b0

# Run checks on the fixed image and directed cases without a dataset or CAD tools.
test:
	$(MAKE) test-models test-all-kernels test-all-c-models
	$(MAKE) test-isa VERSION=b3
	$(MAKE) test-rtl-isa VERSION=b0
	$(MAKE) test-rtl-isa VERSION=b4
	$(MAKE) test-examples

test-full:
	$(MAKE) test
	$(MAKE) spike-all cvw-all

test-examples: check-spike check-cvw check-cvw-host
	scripts/run_cvw.sh examples b0

# Fixed-image PyTorch FP32 / TFLite FP32 / TFLite INT8 validation.
test-models: check-pytorch
	OMP_NUM_THREADS=1 $(LITERT_PYTHON) scripts/benchmark.py tflite --output "$(BENCHMARK)/tflite.json"
	OMP_NUM_THREADS=1 $(PYTORCH_PYTHON) scripts/benchmark.py pytorch --output "$(BENCHMARK)/pytorch.json"
	$(LITERT_PYTHON) scripts/benchmark.py compare --tflite-results "$(BENCHMARK)/tflite.json" \
		--pytorch-results "$(BENCHMARK)/pytorch.json" --output "$(BENCHMARK)/report.md"

test-models-imagenet: check-pytorch
	$(LITERT_PYTHON) scripts/benchmark.py evaluate-tflite --dataset-root "$(IMAGENET_ROOT)" \
		--limit "$(IMAGENET_LIMIT)" --output "$(IMAGENET)/tflite.json"
	$(PYTORCH_PYTHON) scripts/benchmark.py evaluate-pytorch --dataset-root "$(IMAGENET_ROOT)" \
		--limit "$(IMAGENET_LIMIT)" --output "$(IMAGENET)/pytorch.json"
	$(LITERT_PYTHON) scripts/benchmark.py compare-evaluation --tflite-results "$(IMAGENET)/tflite.json" \
		--pytorch-results "$(IMAGENET)/pytorch.json" --output "$(IMAGENET)/report.md"

test-kernels: check-litert
	scripts/fetch-deps.sh --check tflite-reference
	scripts/test_host.sh kernels $(VERSION)

test-all-kernels:
	$(MAKE) test-kernels VERSION=b0
	$(MAKE) test-kernels VERSION=b1
	$(MAKE) test-kernels VERSION=b2
	$(MAKE) test-kernels VERSION=b3

test-c-models: check-litert
	scripts/test_host.sh model $(VERSION)

test-all-c-models:
	$(MAKE) test-c-models VERSION=b0
	$(MAKE) test-c-models VERSION=b1
	$(MAKE) test-c-models VERSION=b2
	$(MAKE) test-c-models VERSION=b3

test-c-models-imagenet: check-litert
	scripts/test_host.sh model $(VERSION) --dataset-root "$(IMAGENET_ROOT)" --limit "$(IMAGENET_LIMIT)" \
		--jobs "$(JOBS)" --report "build/host/$(VERSION)/c_model_imagenet.json"

build-cvw: check-litert
	scripts/run_cvw.sh build $(VERSION)

prepare-rtl: check-cvw-source
	scripts/run_cvw.sh prepare-rtl $(VERSION)

spike-all: check-spike
	scripts/run_cvw.sh spike $(VERSIONS)

$(SPIKE_TARGETS): spike-%: check-spike
	scripts/run_cvw.sh spike $*

cvw: check-cvw check-cvw-host check-litert
	scripts/run_cvw.sh rtl $(VERSION)

cvw-all: check-cvw check-cvw-host check-litert
	scripts/run_cvw.sh rtl $(VERSIONS)

test-isa: VERSION = b3
test-isa: check-spike
	scripts/run_cvw.sh isa-spike $(VERSION)

test-rtl-isa: VERSION = b3
test-rtl-isa: check-cvw check-cvw-host check-litert
	scripts/run_cvw.sh isa-rtl $(VERSION)

vcs dc rtlarch: VERSION = b4
vcs: check-cvw check-litert
	scripts/run_cvw.sh vcs $(VERSION)

dc rtlarch: check-cvw-source
	scripts/run_cvw.sh $@ $(VERSION)
