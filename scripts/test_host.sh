#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 2 )); then
  echo "Usage: scripts/test_host.sh {kernels|model} b0 [model test options]" >&2
  exit 2
fi
mode=$1
variant=$2
shift 2
case "$variant" in
  b[0-3]) version=${variant#b} ;;
  *) echo "Expected a kernel version from b0 to b3" >&2; exit 2 ;;
esac
python="$PWD/envs/litert/.venv/bin/python"
out="${HOST_BUILD_DIR:-$PWD/build_manual/host}/$variant"
mkdir -p "$out"
flags=(-std=c11 -O2 -Wall -Wextra -Werror -fPIC -Isrc/include)
baseline=src/kernels/B0
conv="$baseline/conv2d.c"
depth="$baseline/depthwise_conv2d.c"
packing=()
dispatch=()
clip_objects=()
if (( version >= 1 )); then
  conv=src/kernels/B1/conv2d.c
  packing=(--b1)
fi
if (( version >= 2 )); then depth=src/kernels/B2/depthwise_conv2d.c; fi
if (( version == 3 )); then
  conv=src/kernels/B3/conv2d.c
  depth=src/kernels/B3/depthwise_conv2d.c
  dispatch=(-DCVW_USE_XCLIP8)
  for kernel in "$conv" "$depth"; do
    object="$out/$(basename "$kernel" .c)_xclip8.o"
    "${CC:-gcc}" "${flags[@]}" -DCVW_B3_XCLIP8 -c "$kernel" -o "$object"
    clip_objects+=("$object")
  done
fi
sources=("$baseline"/{add,average_pool2d,fully_connected,quantize,quantized_math,softmax}.c
         "$conv" "$depth" "${clip_objects[@]}")

case "$mode" in
  kernels)
    "${CC:-gcc}" "${flags[@]}" -shared "${sources[@]}" -o "$out/libca_kernels.so"
    "${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-attributes -Wno-unused-parameter -fPIC -shared \
      -Isrc/include -Ideps/sources/tensorflow -Ideps/sources/gemmlowp -Ideps/sources/ruy \
      tests/kernels/ref_kernels.cc \
      deps/sources/tensorflow/tensorflow/lite/kernels/internal/{common,runtime_shape}.cc \
      -o "$out/libtflite_reference.so"
    "$python" tests/kernels/test_kernels.py "$variant" --library-dir "$out"
    ;;
  model)
    "$python" scripts/cdata_generate.py "${packing[@]}" \
      --output-source "$out/efficientnet_lite0_data.c" --output-header "$out/efficientnet_lite0_data.h"
    "${CC:-gcc}" "${flags[@]}" "${dispatch[@]}" -I"$out" -shared \
      src/apps/efficientnet_lite0.c "$out/efficientnet_lite0_data.c" "${sources[@]}" \
      -o "$out/libefficientnet_lite0.so"
    if (( $# == 0 )); then set -- --trace; fi
    "$python" tests/c_model/test_c_model.py --library "$out/libefficientnet_lite0.so" \
      --report "$out/c_model.json" "$@"
    ;;
  *) echo "Usage: scripts/test_host.sh {kernels|model} b0 [model test options]" >&2; exit 2 ;;
esac
