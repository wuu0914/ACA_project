#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 2 )); then
  echo "Usage: scripts/run_cvw.sh {build|prepare-rtl|spike|rtl|isa-spike|isa-rtl|smoke|examples|vcs|dc|rtlarch} b0 [b1 ... b4]" >&2
  exit 2
fi
mode=$1
shift
versions=()
for variant in "$@"; do
  case "$variant" in
    b[0-4]) versions+=("${variant#b}") ;;
    *) echo "Unknown version: $variant" >&2; exit 2 ;;
  esac
done

RISCV="$PWD/deps/tools/riscv"
CVW_SOURCE="$PWD/deps/sources/cvw"
CVW_CC="$PWD/deps/tools/riscv-cvw/bin/riscv64-unknown-elf-gcc"
BUILD=$(realpath -m "${CVW_BUILD_DIR:-build_manual}")
PYTHON="$PWD/envs/litert/.venv/bin/python"
MODEL="$PWD/models/upstream/efficientnet-lite0-int8.tflite"
HOST_TOOLS="$PWD/deps/tools/cvw-host"
if [[ ${CVW_HOST_BIN-$HOST_TOOLS/bin} == "$HOST_TOOLS/bin" && -d "$HOST_TOOLS/bin" ]]; then
  CVW_HOST_BIN="$HOST_TOOLS/bin"
  case "$mode" in
    spike|spike-built|isa-spike|rtl|rtl-built|isa-rtl|smoke|examples)
      export CXX="${CXX:-$HOST_TOOLS/compiler/bin/x86_64-conda-linux-gnu-c++}"
      if [[ -r "$HOST_TOOLS/env.sh" ]]; then source "$HOST_TOOLS/env.sh"; fi
      ;;
  esac
fi
export RISCV
export PATH="${PYTHON%/*}:$PWD/scripts:${CVW_HOST_BIN:+$CVW_HOST_BIN:}$RISCV/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export JOBS="${JOBS:-2}"

flags=(-std=c11 -march=rv64imc -mabi=lp64 -mcmodel=medany -msmall-data-limit=0
       -O2 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin
       -fno-stack-protector -ffunction-sections -fdata-sections -Isrc/include)
link=(-nostdlib -nostartfiles -static -Wl,-T,src/platform/cvw/link.ld -Wl,--gc-sections)
binutils=()
if [[ -x "$PWD/deps/tools/riscv-cvw/libexec/cvw-binutils/as" ]]; then
  binutils=(-B "$PWD/deps/tools/riscv-cvw/libexec/cvw-binutils/")
fi
common=(src/platform/cvw/start.S src/apps/{efficientnet_spike,efficientnet_lite0}.c
        src/kernels/B0/{add,average_pool2d,fully_connected,quantize,softmax}.c)
conv_tune=(-mtune=cvwally -mxqmac8 -mxload-pinc -fira-algorithm=priority -frename-registers)

build_model() {
  local version=$1 out="$BUILD/cvw_b$1"
  local conv=src/kernels/B0/conv2d.c depth=src/kernels/B0/depthwise_conv2d.c
  local -a packing=() rounding=() dispatch=() clip_objects=()
  mkdir -p "$out"
  if (( version >= 1 )); then
    packing=(--b1)
    conv=src/kernels/B1/conv2d.c
  fi
  if (( version >= 2 )); then depth=src/kernels/B2/depthwise_conv2d.c; fi
  if (( version == 3 )); then
    conv=src/kernels/B3/conv2d.c
    depth=src/kernels/B3/depthwise_conv2d.c
    dispatch=(-DCVW_USE_XCLIP8)
    rounding=(-DCVW_B3_ROUND_INSN)
  fi
  "$PYTHON" scripts/cdata_generate.py "${packing[@]}" --model "$MODEL" \
    --output-source "$out/efficientnet_lite0_data.c" \
    --output-header "$out/efficientnet_lite0_data.h"

  if (( version == 3 )); then
    "$CVW_CC" "${binutils[@]}" "${flags[@]}" "${conv_tune[@]}" "${rounding[@]}" -DCVW_B3_XCLIP8 \
      -c "$conv" -o "$out/conv2d_xclip8.o"
    "$CVW_CC" "${binutils[@]}" "${flags[@]}" -mtune=cvwally -mxload-pinc "${rounding[@]}" -DCVW_B3_XCLIP8 \
      -c "$depth" -o "$out/depthwise_conv2d_xclip8.o"
    clip_objects=("$out/conv2d_xclip8.o" "$out/depthwise_conv2d_xclip8.o")
  fi
  if (( version >= 1 )); then
    "$CVW_CC" "${binutils[@]}" "${flags[@]}" "${conv_tune[@]}" "${rounding[@]}" \
      -c "$conv" -o "$out/conv2d.o"
    conv="$out/conv2d.o"
  fi
  if (( version >= 2 )); then
    "$CVW_CC" "${binutils[@]}" "${flags[@]}" -mtune=cvwally -mxload-pinc "${rounding[@]}" \
      -c "$depth" -o "$out/depthwise_conv2d.o"
    depth="$out/depthwise_conv2d.o"
  fi
  riscv64-unknown-elf-gcc "${flags[@]}" "${link[@]}" "${dispatch[@]}" -I"$out" \
    "${common[@]}" src/kernels/B0/quantized_math.c "$out/efficientnet_lite0_data.c" \
    "$BUILD/common/test_data.c" "${clip_objects[@]}" "$conv" "$depth" -o "$out/efficientnet_spike.elf"
}

build_models() {
  local version built_b3=0
  mkdir -p "$BUILD/common"
  "$PYTHON" scripts/cIO_prepare.py --model "$MODEL" --image models/testdata/panda.jpg \
    --output-data "$BUILD/common/test_data.c" --output-macs "$BUILD/common/estimated_macs.txt"
  for version in "${versions[@]}"; do
    if (( version == 4 )); then
      if (( ! built_b3 )); then
        build_model 3
        built_b3=1
      fi
      mkdir -p "$BUILD/cvw_b4"
      cp "$BUILD/cvw_b3/efficientnet_spike.elf" "$BUILD/cvw_b4/"
      cmp "$BUILD"/cvw_b{3,4}/efficientnet_spike.elf
    else
      if (( version == 3 && built_b3 )); then continue; fi
      build_model "$version"
      if (( version == 3 )); then built_b3=1; fi
    fi
  done
}

spike_extensions() {
  local version=$1 output=$2
  extensions=()
  if (( version == 0 )); then return; fi
  local -a names=(xqmac8 xqload_pinc) sources=()
  if (( version >= 3 )); then names+=(xq31round xshrround xclip8); fi
  local name
  for name in "${names[@]}"; do
    sources+=("src/platform/spike/$name.cc")
    extensions+=("--extension=$name")
  done
  "${CXX:-g++}" -std=c++20 -O2 -shared -fPIC -I"$RISCV/include" "${sources[@]}" -o "$output"
  extensions=(--extlib="$output" "${extensions[@]}")
}

run_spike() {
  local version=$1 elf="$BUILD/cvw_b$1/efficientnet_spike.elf"
  local profile="$BUILD/cvw_b$1/spike"
  mkdir -p "$profile"
  spike_extensions "$version" "$profile/extensions.so"
  spike -g --isa=rv64imc -m16 "${extensions[@]}" "$elf" \
    > "$profile/spike.stdout" 2> "$profile/spike.histogram"
  awk 'NF == 2 && length($1) == 8 && $1 ~ /^80[0-7][[:xdigit:]]+$/ {sum += $2}
       END {if (!sum) exit 1; printf "%.0f\n", sum}' "$profile/spike.histogram" > "$profile/retired.txt"
  printf 'CVW_B%s Spike PASS, retired=%s\n' "$version" "$(cat "$profile/retired.txt")"
  riscv64-unknown-elf-objdump -d -S "$elf" > "$profile/instruction_list.txt"
  ln -sfn ../efficientnet_spike.elf "$profile/"
  "$PYTHON" scripts/spike_viewer.py "$profile" --estimated-macs "$BUILD/common/estimated_macs.txt" \
    --output "$profile/spike_viewer.html"
}

checkout_cvw() {
  local destination=$1 commit
  commit=$(sed -n 's/^commit = "\(.*\)"$/\1/p' deps/manifests/cvw.toml)
  git clone --quiet --no-checkout "$CVW_SOURCE" "$destination"
  git -C "$destination" checkout --quiet --detach "$commit"
}

# Use a separate CV-Wally checkout for each configuration.
prepare_rtl() {
  local version=$1
  export WALLY="$BUILD/cvw_b$version/cvw"
  config=rv64imc
  if (( version == 4 )); then config=rv64imc_div2; fi
  if [[ -s "$WALLY/config/deriv/$config/config.vh" ]]; then return; fi
  if [[ -e "$WALLY" ]]; then
    echo "$WALLY has no generated $config configuration. Set CVW_BUILD_DIR to a fresh directory." >&2
    return 1
  fi
  local patch
  checkout_cvw "$WALLY"
  local -a patches=(rv64imc rv64imc_tb rv64imc_ppa)
  if (( version >= 1 )); then patches+=(xqmac8 xload_pinc); fi
  if (( version >= 3 )); then patches+=(xrequantize); fi
  if (( version == 4 )); then patches+=(mul32x4); fi
  for patch in "${patches[@]}"; do
    git -C "$WALLY" apply "$PWD/src/platform/cvw/$patch.patch"
  done
  if (( version == 4 )); then
    cat >> "$WALLY/config/derivlist.txt" <<'CONFIG'

deriv rv64imc_div2 rv64i rv64imc
IDIV_BITSPERCYCLE 32'd2
CONFIG
  fi
  LC_ALL=C PATH="$PATH:$WALLY/bin" make -C "$WALLY" deriv
  test -s "$WALLY/config/deriv/$config/config.vh"
}

run_rtl() {
  local elf=$1 log=$2
  PATH="$PATH:$WALLY/bin" "$PYTHON" "$WALLY/bin/wsim" "$config" "$elf" --sim verilator > "$log" 2>&1 || {
    tail -30 "$log" >&2
    return 1
  }
  grep 'SUCCESS! All tests ran without failures.' "$log"
  if [[ $config != rv64i ]]; then grep 'CVW cycles=' "$log"; fi
}

run_vcs() {
  local variant="cvw_b$1" dir="$BUILD/cvw_b$1/vcs"
  local elf="$dir/efficientnet_spike.elf"
  mkdir -p "$dir"
  cp "$BUILD/$variant/efficientnet_spike.elf" "$elf"
  elf2hex "$elf" "$elf.memfile"
  cd "$WALLY/sim/vcs"
  printf 'Compiling VCS for %s. Log: %s/compile.log\n' "$config" "$dir"
  if ! "$PYTHON" ./run_vcs compile "$config" "$variant" --wkdir "$dir/work" > "$dir/compile.log" 2>&1; then
    tail -20 "$dir/compile.log" >&2
    return 1
  fi
  "$PYTHON" ./run_vcs run "$config" "$variant" --wkdir "$dir/work" \
    --args "+ElfFile=$elf" 2>&1 | tee "$dir/run.log"
  if ! grep -Fq 'SUCCESS! All tests ran without failures.' "$dir/run.log" ||
     ! grep -Fq 'CVW cycles=' "$dir/run.log"; then
    echo "VCS did not report a golden PASS and cycle count. See $dir/run.log" >&2
    return 1
  fi
}

run_synthesis() {
  local dir="$WALLY/synthDC" freq=${FREQ:-450}
  local setup=${CVW_SYNTH_SETUP:-$CVW_SOURCE/synthDC}
  local target=synth tech=saed32psyn settings=.synopsys_dc.setup tcl=synth.tcl maxopt=1
  if [[ $mode == rtlarch ]]; then
    target=rtlarch tech=saed32 settings=.synopsys_rtl_arch.setup tcl=synth_rtlarch.tcl maxopt=0
  fi
  if [[ ! "$freq" =~ ^[0-9]+([.][0-9]+)?$ || ! "$freq" =~ [1-9] ]]; then
    echo "FREQ must be a positive number in MHz." >&2
    return 2
  fi
  local file
  for file in Makefile "$settings" "scripts/$tcl" scripts/wrapperGen.py; do
    if [[ ! -s "$setup/$file" ]]; then
      echo "Missing $setup/$file. Set up synthDC on the workstation or set CVW_SYNTH_SETUP." >&2
      return 1
    fi
    if [[ ! "$setup/$file" -ef "$dir/$file" ]]; then cp "$setup/$file" "$dir/$file"; fi
  done
  if [[ -d "$setup/lib/ndm" && ! -e "$dir/lib/ndm" && ! -L "$dir/lib/ndm" ]]; then
    mkdir -p "$dir/lib"
    ln -s "$(realpath "$setup/lib/ndm")" "$dir/lib/ndm"
  fi

  # Each invocation gets a new report directory, even when it starts in the same minute.
  mkdir -p "$dir/runs"
  local run
  run=$(mktemp -d "$dir/runs/${target}_${config}_${freq}MHz_XXXXXX")
  PATH="$WALLY/bin:$PATH" make -j1 -C "$dir" "$target" DESIGN=wallypipelinedcore \
    CONFIG="$config" TECH="$tech" FREQ="$freq" USESRAM=0 SAIFPOWER=0 MAXOPT="$maxopt" \
    RTLARCH_MODE=full OUTPUTDIR="runs/${run##*/}" 2>&1 | tee "$run/driver.log"
  # The upstream recipes pipe the CAD program through tee. Check for tool errors and actual reports.
  if grep -E '^[[:space:]]*(Error|Fatal):' "$run/driver.log" ||
     ! grep -Eq '^[[:space:]]*Total cell area:' "$run/reports/area.rep" ||
     ! grep -Eq '^[[:space:]]*Startpoint:' "$run/reports/timing.rep" ||
     [[ $target == synth && ! -s "$run/mapped/wallypipelinedcore.sv" ]]; then
    echo "Synthesis did not produce complete core reports. See $run/driver.log" >&2
    return 1
  fi
  printf 'Synthesis reports: %s/reports\n' "$run"
}

require_tool() {
  if ! command -v "$1" >/dev/null; then
    echo "Add $1 to PATH on the Synopsys workstation." >&2
    return 127
  fi
}

run_rv64i_example() {
  local name=$1 out="$BUILD/examples" source
  mkdir -p "$out"
  export WALLY="$out/$name-rtl"
  if [[ ! -d "$WALLY" ]]; then
    checkout_cvw "$WALLY"
    if [[ $name == xadd1 ]]; then
      git -C "$WALLY" apply "$PWD/tests/examples/cvw_rtl_sim/cvw_xadd1.patch"
      cp tests/examples/cvw_rtl_sim/xadd1.sv "$WALLY/src/ieu/"
    fi
  fi
  config=rv64i
  source="tests/examples/cvw_rtl_sim/test_$name.c"
  riscv64-unknown-elf-gcc "${flags[@]}" -march=rv64i "${link[@]}" \
    src/platform/cvw/start.S "$source" -o "$out/$name.elf"
  run_rtl "$out/$name.elf" "$out/$name.verilator.log"
}

run_examples() {
  local out="$BUILD/examples" tutorial=tests/examples/C_to_spike
  local example=tests/examples/custom_instruction
  mkdir -p "$out"
  riscv64-unknown-elf-gcc "${flags[@]}" -nostdlib -nostartfiles -static -Wl,--gc-sections \
    -Wl,-T,"$tutorial/link.ld" "$tutorial/start.S" "$tutorial/hello.c" -o "$out/hello.elf"
  spike --isa=rv64imc "$out/hello.elf"
  echo 'Tutorial hello in Spike PASS'
  "${CXX:-g++}" -std=c++20 -O2 -fPIC -shared -I"$RISCV/include" "$example/xqmac8.cc" -o "$out/libxqmac8.so"
  riscv64-unknown-elf-gcc "${flags[@]}" -nostdlib -nostartfiles -static -Wl,--gc-sections \
    -Wl,-T,"$tutorial/link.ld" "$tutorial/start.S" "$example/xqmac8_test.c" -o "$out/xqmac8.elf"
  spike --isa=rv64imc --extlib="$out/libxqmac8.so" --extension=xqmac8 "$out/xqmac8.elf"
  echo 'Tutorial Xqmac8 in Spike PASS'
  run_rv64i_example cvw_smoke
  run_rv64i_example xadd1
}

run_isa_tests() {
  local version=$1 out="$BUILD/cvw_b$1/isa"
  local test elf
  local -a tests=()
  mkdir -p "$out"
  if [[ "$mode" == isa-rtl ]]; then
    prepare_rtl "$version"
    tests+=(tests/rtl_sim/test_rv64imc.c)
    if (( version >= 1 )); then tests+=(tests/rtl_sim/test_cvw_b1.c); fi
  else
    if (( version == 0 )); then
      echo 'B0 has no custom ISA. Use make test-rtl-isa VERSION=b0 for the RV64IMC smoke test.' >&2
      return 2
    fi
    spike_extensions "$version" "$out/extensions.so"
  fi
  if (( version >= 1 )); then tests+=(tests/isa/{test_xqmac8,test_xload_pinc}.c); fi
  if (( version >= 3 )); then tests+=(tests/isa/{test_xrequantize,test_xclip8}.c); fi
  for test in "${tests[@]}"; do
    elf="$out/$(basename "$test" .c).elf"
    case "$test" in
      tests/isa/test_xqmac8.c|tests/isa/test_xload_pinc.c)
        "$CVW_CC" "${binutils[@]}" "${flags[@]}" "${link[@]}" -mtune=cvwally -mxqmac8 -mxload-pinc \
          src/platform/cvw/start.S "$test" -o "$elf"
        ;;
      *)
        riscv64-unknown-elf-gcc "${flags[@]}" "${link[@]}" -DCVW_B3_ROUND_INSN \
          src/platform/cvw/start.S "$test" -o "$elf"
        ;;
    esac
    if [[ "$mode" == isa-rtl ]]; then
      run_rtl "$elf" "$elf.verilator.log"
    else
      spike --isa=rv64imc -m16 "${extensions[@]}" "$elf"
    fi
    printf 'CVW_B%s %s PASS: %s\n' "$version" "$mode" "$test"
  done
}

case "$mode" in
  build) build_models ;;
  prepare-rtl) for version in "${versions[@]}"; do prepare_rtl "$version"; done ;;
  spike|spike-built)
    if [[ "$mode" == spike ]]; then build_models; fi
    for version in "${versions[@]}"; do run_spike "$version"; done
    ;;
  rtl|rtl-built)
    if [[ "$mode" == rtl ]]; then build_models; fi
    for version in "${versions[@]}"; do
      prepare_rtl "$version"
      run_rtl "$BUILD/cvw_b$version/efficientnet_spike.elf" "$WALLY/verilator.log"
    done
    ;;
  isa-spike|isa-rtl) for version in "${versions[@]}"; do run_isa_tests "$version"; done ;;
  smoke) run_rv64i_example cvw_smoke ;;
  examples) run_examples ;;
  vcs)
    require_tool vcs
    build_models
    for version in "${versions[@]}"; do
      prepare_rtl "$version"
      (run_vcs "$version")
    done
    ;;
  dc|rtlarch)
    if [[ $mode == dc ]]; then require_tool dc_shell-xg-t; else require_tool rtl_shell; fi
    for version in "${versions[@]}"; do
      prepare_rtl "$version"
      run_synthesis
    done
    ;;
  *) echo "Unknown command: $mode" >&2; exit 2 ;;
esac
