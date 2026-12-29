# Quantized Neural-Network Acceleration on RV64IMC

This project evaluates software and ISA/RTL extensions for EfficientNet-Lite0
integer-only inference on bare-metal RV64IMC, using Spike for ISA-level analysis
and, finally, CV-Wally for hardware-level evaluation.

## What I have done

- Verified EfficientNet-Lite0 W8A8 workload & evaluated its PyTorch FP32, TFLite FP32, and TFLite INT8 models on ImageNet.
- Implemented every required quantized C kernel and a complete integer-only C
  inference model with byte-exact TFLite reference checks.
- Cross-compiled the full model as a RV64IMC bare-metal ELF and
  executed it on Spike without floating-point or operating-system support.
- Measured instruction mix, memory instructions, major-operator contribution,
  MACs per instruction, code size, and custom-instruction utilization.
- Implemented the final B0–B4 configurations for CV-Wally. B1 accelerates Conv,
  B2 accelerates Depthwise Conv, B3 accelerates requantization, and B4 revises
  the multiplier and divider for timing.
- Verified the five final configurations against TFLite on Spike and Verilator.
  B4 achieves **9.14× cycle speedup over B0**, with a **10.97% larger core cell area**
  at the common 450 MHz synthesis target.


## Environment Setup

### Supported host

Tested on Ubuntu 26.04.1 LTS (x86-64). Install the required host tools before
running `make setup`:

```sh
sudo apt update
sudo apt install -y build-essential git python3 curl ca-certificates xz-utils \
    device-tree-compiler libboost-regex-dev verilator \
    patch libgmp-dev libmpfr-dev libmpc-dev
```

Install [`uv`](https://docs.astral.sh/uv/):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### Project Dependency

The pinned downloads are declared in `deps/manifests/*.toml` and
`models/manifest.toml`. `make setup` downloads or builds:

- RISC-V GCC 16.1.0 and Binutils 2.47, plus the patched GCC for B1–B4
- Spike 1.1.1-dev at commit `02b1dc182164bb73b19b050676dd89f0834f8b2e`
- TensorFlow Lite reference source, gemmlowp, and Ruy
- CV-Wally source at commit `9b1fc25b225566124ccf51aff9a78468eb63cae1`
- EfficientNet-Lite0 INT8 and FP32 TFLite models
- EfficientNet-Lite0 PyTorch weights and the panda test image
- Locked LiteRT and PyTorch Python environments

Run `make setup` for the complete environment. The first run compiles Spike
and the patched GCC from source, which can take several minutes. `make` and
`make help` list the available targets. To install or check just one part, use these targets.

| Command | What it does |
| --- | --- |
| `make setup` | Check host tools, fetch dependencies, sync both Python environments, and build Spike and the patched GCC. |
| `make deps` | Run all five `fetch-*` targets below. |
| `make fetch-toolchain` | Install the pinned RISC-V GCC and Binutils. |
| `make fetch-spike` | Fetch the pinned Spike source. |
| `make fetch-model` | Fetch models and fixed test inputs. |
| `make fetch-tflite-reference` | Fetch the TFLite C++ reference, gemmlowp, and Ruy. |
| `make fetch-cvw` | Fetch the pinned CV-Wally source. |
| `make build-spike` | Build and install Spike. `JOBS=8` controls the build. |
| `make build-cvw-gcc` | Build or reuse the patched RISC-V GCC. `JOBS=8` controls the build. |
| `make envs` | Sync both Python environments. |
| `make env-litert` | Sync the LiteRT environment. |
| `make env-pytorch` | Sync the PyTorch environment. |
| `make check-host` | Check `dtc` and the host Boost dependencies. |
| `make check-uv` | Check that `uv` is in `PATH`. |
| `make check-litert` | Check the models and the LiteRT Python environment. |
| `make check-pytorch` | Check the models and both Python environments. |
| `make check-spike` | Check models, LiteRT, the RISC-V toolchain, and Spike. |
| `make check-cvw-source` | Check the pinned CV-Wally source. |
| `make check-cvw` | Check the CV-Wally source, RISC-V toolchain, and `elf2hex`. |
| `make check-cvw-host` | Check Verilator on the host. |

For host Boost installed outside `/usr`, supply `HOST_PREFIX` and, if needed,
`HOST_LIBDIR` to `make setup` or `make build-spike`.

B0 uses the stock cross-compiler. `make setup` also installs the patched GCC
needed by B1–B4. [Patched GCC setup](GCC_SETUP.md)

Setup tries the official TFLite archive first, then the pinned mirror if the
archive is unavailable. Each download has its own SHA-256 in the model
manifest. The mirror adds metadata and labels to the same inference graph and
weights. If you already have the official archive, you can supply it using
`make setup MODEL_ARCHIVE=/path/to/efficientnet-lite0.tar.gz`.

### Download Dataset (Optional)

ImageNet is optional. Without it, the included panda image and generated kernel
inputs are sufficient for model and kernel checks:

```sh
make test-models
make test-all-kernels
make test-c-models
```

To use a local validation archive, keep `LOC_val_solution.csv` and
`LOC_synset_mapping.txt` beside it, then run:

```sh
make dataset IMAGENET_ARCHIVE=/path/to/ILSVRC2012_img_val.tar
```

If the annotation files are elsewhere, set `IMAGENET_LABELS` and
`IMAGENET_SYNSETS` to their locations.

Without a local archive, install and authenticate the Kaggle CLI, accept the
[competition rules](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/rules),
and download through Kaggle:

```sh
uv tool install kaggle
kaggle auth login
make dataset
```

The Kaggle fallback downloads its combined competition image archive; providing
the validation-only archive uses substantially less download and disk space.

The prepared 50,000-image validation set is stored under
`models/dataset/imagenet/`. Verify it without downloading anything with:

```sh
make check-dataset
```

## What to run

### Test suites and host tests

| Command | What it runs |
| --- | --- |
| `make test` | Run the fixed-image Python benchmarks, B0–B3 host kernel and model tests, Spike ISA tests, B0 and B4 RTL ISA tests, and the tutorial examples. |
| `make test-full` | Run `make test` plus full-model Spike and Verilator for B0–B4. |
| `make test-models` | Compare PyTorch FP32, TFLite FP32, and TFLite INT8 on the panda image. |
| `make test-kernels VERSION=b3` | Compare one version's C kernels against TFLite C++. Accepts `b0` through `b3` and defaults to `b0`. |
| `make test-all-kernels` | Run the kernel tests for all four versions. |
| `make test-c-models VERSION=b3` | Compare the final output and all 64 operator outputs with TFLite on the panda image. Accepts `b0` through `b3` and defaults to `b0`. |
| `make test-all-c-models` | Run the fixed-image C model check for all four versions. |
| `make test-models-imagenet` | Evaluate PyTorch FP32, TFLite FP32, and TFLite INT8 on ImageNet and write a comparison report. |
| `make test-c-models-imagenet VERSION=b3` | Compare each ImageNet image's final 1,000-byte C output with TFLite. Accepts `b0` through `b3` and defaults to `b0`. |

The two ImageNet tests use `IMAGENET_ROOT=models/dataset/imagenet` and
`IMAGENET_LIMIT=50000` by default. After `make dataset`, use `IMAGENET_LIMIT=100`
for a subset. `JOBS=8` sets the number of workers for the C model test.

### Spike and CV-Wally

| Command | What it runs |
| --- | --- |
| `make build-cvw VERSION=b4` | Build the full-model ELF. B4 reuses the B3 ELF. |
| `make prepare-rtl VERSION=b4` | Prepare the pinned, patched CV-Wally checkout and generate its configuration. |
| `make spike-b0`, `make spike-b1`, `make spike-b2`, `make spike-b3`, `make spike-b4` | Run one version's full model in Spike and generate its HTML viewer. |
| `make spike-all` | Run all five Spike versions. |
| `make cvw VERSION=b4` | Run the full model in Verilator and report cycles, retired instructions, and CPI. |
| `make cvw-all` | Run all five Verilator versions. |
| `make test-isa VERSION=b3` | Run directed custom-instruction tests in Spike. Accepts `b1` through `b4` and defaults to `b3`. |
| `make test-rtl-isa VERSION=b4` | Run RV64IMC and applicable custom-instruction tests in Verilator. Accepts `b0` through `b4` and defaults to `b3`. |
| `make cvw-smoke` | Run the RV64I smoke test in Verilator. |
| `make test-examples` | Run the tutorial's hello and original Xqmac8 examples in Spike, and RV64I smoke and Xadd1 in Verilator. |

`build-cvw`, `prepare-rtl`, and `cvw` accept `VERSION=b0` through `b4` and
default to `b0`. Set `CVW_BUILD_DIR` to use a separate output directory for
these targets and the Spike, ISA, tutorial and CAD targets.

### Synopsys workstation

Put the workstation's Synopsys commands in `PATH`. For synthesis, use the
course guide to configure the SAED32 libraries and the CV-Wally `synthDC`
Makefile, setup files, and Tcl scripts. The targets use the setup in
`deps/sources/cvw/synthDC/` by default. Set `CVW_SYNTH_SETUP=/path/to/synthDC`
when the configured copy is elsewhere. RTL Architect uses the standard-cell
NDM from that setup. If the setup reads `SAED32` from the environment, run
`export SAED32=/path/to/your/SAED32` before starting synthesis.

| Command | What it runs |
| --- | --- |
| `make vcs VERSION=b4` | Compile CV-Wally with VCS and run the full model against TFLite golden. |
| `make dc VERSION=b4 FREQ=600` | Synthesize `wallypipelinedcore` with Design Compiler and SAED32 topographical mode. |
| `make rtlarch VERSION=b4 FREQ=600` | Run RTL Architect full physical estimation for the core using SAED32. |

All three targets default to B4 and accept `VERSION=b0` through `b4`.
The two synthesis targets default to `FREQ=450` MHz. For B4 they use
`rv64imc_div2` with the four 32×32 multipliers. The core reports exclude
the behavioral instruction and data memories. Run any ImageNet or Synopsys
target separately from `make test-full`.

### Output directories

| Path | Contents |
| --- | --- |
| `build/benchmark/` | Python benchmark JSON and Markdown reports, with ImageNet under `imagenet/`. |
| `build/host/bN/` | Host libraries, C model data, and fixed-image or ImageNet comparisons. |
| `build/common/`, `build/cvw_bN/` | Shared input and golden vectors, per-version model data, and ELF. |
| `build/cvw_bN/spike/` | Histogram, disassembly, retired count, and `spike_viewer.html`. |
| `build/cvw_bN/isa/`, `build/examples/` | Directed ISA and tutorial test programs and logs. |
| `build/cvw_bN/cvw/verilator.log` | Full-model Verilator log. |
| `build/cvw_bN/vcs/` | Full-model VCS `compile.log` and `run.log` plus the simulation workspace. |
| `build/cvw_bN/cvw/synthDC/runs/` | Per-run synthesis log, reports, and available mapped outputs. |

Use `build/` for Make outputs and `build_manual/` for hand-run commands and
experiments.
Running `scripts/spike_viewer.py cvw_b4` by hand reads the Make histogram and
writes the HTML under `build_manual/cvw_b4/spike/`.

## Final results

| Version | Spike retired instructions | Verilator cycles | Cycle speedup vs B0 | 450 MHz core cell area (µm²) |
| --- | ---: | ---: | ---: | ---: |
| B0 | 4,449,649,995 | 5,559,825,032 | 1.00× | 88,911.01 |
| B1 | 1,500,319,995 | 1,802,686,825 | 3.08× | 98,940.55 |
| B2 | 798,449,995 | 897,103,801 | 6.20× | 98,940.55 |
| B3 | 553,979,995 | 608,618,322 | 9.14× | 101,573.99 |
| B4 | 553,979,995 | 608,628,578 | 9.14× | 98,662.77 |

B4 uses the B3 ELF. Its 600 MHz core synthesis has +0.10 ns setup slack and
105,397.33 µm² of cell area. The area excludes the external behavioral IROM and
DTIM.

## Submit Checklist

- Source code in C/C++ for the bare-metal workload: `src/apps/` and `src/kernels/`
- Quantized model in Python: will be download by `make setup`
- Spike/custom ISA implementation source codes: `src/platform/spike/`
- Verification tests for the added instructions: `tests/isa/` and `tests/rtl_sim/`
- CV-Wally RTL changes: `src/platform/cvw/`
- Reproducible benchmark scripts: `scripts/` and `Makefile`

## AI Usage

- To write scripts but important tests (e.g. benchmark.py, cdata_generate.py, etc) are inspected by myself.
- To write small tests, such as the corner cases in `test_kernels.py`.
- To accelerate coding. For example, tell him to write a pretty table output, write a new instruction as what I specified, or to generate a certain format of data output in cdata_generate.py.
