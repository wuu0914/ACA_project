#!/usr/bin/env python3
"""
    A testbench for our C kernels against TFLite reference kernels.
    Folw:
        Prepare a corner testcase
        Send the same tensors to our kernels and TFLite
        Compare bytes
"""

import argparse
import ctypes as C
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# These structures must have the same field order as src/include/ca_kernels.h.
def c_int_fields(names):
    return [(name, C.c_int) for name in names.split()]


class Conv2DParams(C.Structure):
    _fields_ = c_int_fields(
        "batches input_H input_W input_C filter_H filter_W filter_input_C "
        "output_H output_W output_C stride_H stride_W dilation_H dilation_W "
        "pad_H pad_W input_offset output_offset activation_min activation_max"
    )


class DepthwiseConv2DParams(C.Structure):
    _fields_ = c_int_fields(
        "batches input_H input_W input_C filter_H filter_W output_H output_W "
        "output_C depth_multiplier stride_H stride_W dilation_H dilation_W "
        "pad_H pad_W input_offset output_offset activation_min activation_max"
    )


class AddParams(C.Structure):
    _fields_ = c_int_fields(
        "size input1_offset input2_offset output_offset left_shift "
        "input1_multiplier input1_shift input2_multiplier input2_shift "
        "output_multiplier output_shift activation_min activation_max"
    )


class AveragePool2DParams(C.Structure):
    _fields_ = c_int_fields(
        "batches input_H input_W input_C output_H output_W filter_H filter_W "
        "stride_H stride_W pad_H pad_W activation_min activation_max"
    )


class FullyConnectedParams(C.Structure):
    _fields_ = c_int_fields(
        "batches input_C output_C input_offset output_offset "
        "activation_min activation_max"
    )


def pointer(array, c_type):
    return array.ctypes.data_as(C.POINTER(c_type))


def quantize_multiplier(real_multiplier):
    """real_multiplier ~= multiplier / 2^31 * 2^shift."""
    significand, shift = math.frexp(real_multiplier)
    multiplier = math.floor(significand * (1 << 31) + 0.5)
    if multiplier == 1 << 31:
        multiplier //= 2
        shift += 1
    return multiplier, shift


def corner(size, dtype=np.int8, zero_point=0, reverse=False):
    """Repeat min, max, zero-point, and their neighboring values for testcases generation."""
    limits = np.iinfo(dtype)
    pattern = np.array([
        limits.min, limits.min + 1, zero_point - 1, zero_point,
        zero_point + 1, limits.max - 1, limits.max,
    ])
    pattern = np.clip(pattern, limits.min, limits.max).astype(dtype)
    if reverse:
        pattern = pattern[::-1]
    return np.ascontiguousarray(np.resize(pattern, size))


def byte_exact(name, ours, tflite):
    """Raise AssertionError if the two arrays differ, otherwise PASS."""
    if np.array_equal(ours, tflite):
        print(f"PASS  {name}")
        return

    different = np.flatnonzero(ours != tflite)
    first = int(different[0])
    raise AssertionError(
        f"{name}: {different.size} byte(s) differ; first index {first}: "
        f"C={ours[first]}, TFLite={tflite[first]}"
    )


def test_quantize():
    # uint8 -> int8
    # Input preparation
    source = corner(37, np.uint8, zero_point=131)
    multiplier, shift = quantize_multiplier(0.75)
    arguments = (37, 131, 3, multiplier, shift)

    # Output storage
    ours = np.empty(37, np.int8)
    tflite = np.empty(37, np.int8)

    # Run 
    OURS.quantize_u8_to_s8(pointer(source, C.c_uint8), pointer(ours, C.c_int8), *arguments)
    TFLITE.tflite_ref_quantize_u8_to_s8(pointer(source, C.c_uint8), pointer(tflite, C.c_int8), *arguments)
    byte_exact("QUANTIZE uint8 -> int8", ours, tflite)

    # int8 -> uint8
    # Input preparation
    source = corner(37, np.int8, zero_point=-128)
    multiplier, shift = quantize_multiplier(1.0)
    arguments = (37, -128, 0, multiplier, shift)

    # Output storage
    ours = np.empty(37, np.uint8)
    tflite = np.empty(37, np.uint8)

    # Run
    OURS.quantize_s8_to_u8(pointer(source, C.c_int8), pointer(ours, C.c_uint8), *arguments)
    TFLITE.tflite_ref_quantize_s8_to_u8(pointer(source, C.c_int8), pointer(tflite, C.c_uint8), *arguments)
    byte_exact("QUANTIZE int8 -> uint8", ours, tflite)


def test_conv2d():
    # Input Preparation
    # N/H/W/C, filter H/W/input C, output H/W/C, stride H/W, dilation H/W,
    # pad H/W, offsets, activation clamp.
    p = Conv2DParams(1, 4, 5, 2, 3, 3, 2, 2, 3, 3,
                     2, 2, 1, 1, 0, 1, 11, -7, -100, 100)
    source = corner(p.batches * p.input_H * p.input_W * p.input_C,
                    zero_point=-p.input_offset)
    weights = corner(p.output_C * p.filter_H * p.filter_W * p.filter_input_C,
                     reverse=True)
    bias = np.arange(p.output_C, dtype=np.int32) * 97 - 101
    scales = [quantize_multiplier(scale)
              for scale in np.linspace(0.017, 0.41, p.output_C)]
    multipliers = np.array([value[0] for value in scales], np.int32)
    shifts = np.array([value[1] for value in scales], np.int32)
    inputs = (pointer(source, C.c_int8), pointer(weights, C.c_int8),
              pointer(bias, C.c_int32), pointer(multipliers, C.c_int32),
              pointer(shifts, C.c_int32))

    # Output storage
    ours = np.empty(p.batches * p.output_H * p.output_W * p.output_C, np.int8)
    tflite = np.empty_like(ours)

    # Run
    OURS.conv2d_s8(*inputs, pointer(ours, C.c_int8), C.byref(p))
    TFLITE.tflite_ref_conv2d_s8(*inputs, pointer(tflite, C.c_int8), C.byref(p))
    byte_exact("CONV_2D 3x3 stride-2 SAME", ours, tflite)


def test_depthwise_conv2d():
    # Input Preparation
    # N/H/W/C, filter H/W, output H/W/C, depth multiplier,
    # stride H/W, dilation H/W, pad H/W, offsets, activation clamp.
    p = DepthwiseConv2DParams(1, 5, 6, 2, 5, 5, 3, 3, 2, 1,
                              2, 2, 1, 1, 2, 2, -7, 5, -128, 127)
    source = corner(p.batches * p.input_H * p.input_W * p.input_C,
                    zero_point=-p.input_offset)
    weights = corner(p.filter_H * p.filter_W * p.output_C, reverse=True)
    bias = np.arange(p.output_C, dtype=np.int32) * 53 - 71
    scales = [quantize_multiplier(scale) for scale in np.linspace(0.013, 0.29, p.output_C)]
    multipliers = np.array([value[0] for value in scales], np.int32)
    shifts = np.array([value[1] for value in scales], np.int32)
    inputs = (pointer(source, C.c_int8), pointer(weights, C.c_int8),
              pointer(bias, C.c_int32), pointer(multipliers, C.c_int32),
              pointer(shifts, C.c_int32))
    
    # Output storage
    ours = np.empty(p.batches * p.output_H * p.output_W * p.output_C, np.int8)
    tflite = np.empty_like(ours)

    # Run
    OURS.depthwise_conv2d_s8(*inputs, pointer(ours, C.c_int8), C.byref(p))
    TFLITE.tflite_ref_depthwise_conv2d_s8(*inputs, pointer(tflite, C.c_int8), C.byref(p))
    byte_exact("DEPTHWISE_CONV_2D 5x5 stride-2 SAME", ours, tflite)


def test_add():
    # Input Preparation
    size = 41
    scale1, scale2, output_scale = 0.031, 0.047, 0.052
    common_scale = 2.0 * max(scale1, scale2)
    m1, s1 = quantize_multiplier(scale1 / common_scale)
    m2, s2 = quantize_multiplier(scale2 / common_scale)
    mo, so = quantize_multiplier(common_scale / ((1 << 20) * output_scale))
    # size, three offsets, left shift, three multiplier/shift pairs, clamp.
    p = AddParams(size, 12, -7, -3, 20, m1, s1, m2, s2, mo, so, -120, 115)
    input1 = corner(size, zero_point=-p.input1_offset)
    input2 = corner(size, zero_point=-p.input2_offset, reverse=True)
    inputs = (pointer(input1, C.c_int8), pointer(input2, C.c_int8), C.byref(p))

    # Output storage
    ours = np.empty(size, np.int8)
    tflite = np.empty_like(ours)

    # Run
    OURS.add_s8(*inputs, pointer(ours, C.c_int8))
    TFLITE.tflite_ref_add_s8(*inputs, pointer(tflite, C.c_int8))
    byte_exact("ADD mixed scales", ours, tflite)


def test_average_pool2d():
    # Input Preparation
    # Input N/H/W/C, output H/W, filter H/W, stride H/W, pad H/W, clamp.
    p = AveragePool2DParams(1, 4, 5, 3, 2, 3, 3, 3, 2, 2, 1, 1, -100, 100)
    source = corner(p.batches * p.input_H * p.input_W * p.input_C)

    # Output storage
    ours = np.empty(p.batches * p.output_H * p.output_W * p.input_C, np.int8)
    tflite = np.empty_like(ours)

    OURS.average_pool2d_s8(pointer(source, C.c_int8), pointer(ours, C.c_int8), C.byref(p))
    TFLITE.tflite_ref_average_pool2d_s8(pointer(source, C.c_int8), pointer(tflite, C.c_int8), C.byref(p))
    byte_exact("AVERAGE_POOL_2D padded windows", ours, tflite)


def test_fully_connected():
    # Input Preparation
    # Batches, input/output channels, input/output offsets, clamp.
    p = FullyConnectedParams(2, 7, 5, 17, -11, -128, 127)
    source = corner(p.batches * p.input_C, zero_point=-p.input_offset)
    weights = corner(p.output_C * p.input_C, reverse=True)
    bias = np.arange(p.output_C, dtype=np.int32) * 113 - 207
    input_scale = np.float32(0.023529412)
    output_scale = np.float32(0.09174982)
    weight_scales = np.full(p.output_C, np.float32(0.00381672))
    multiplier, shift = quantize_multiplier(float(input_scale * weight_scales[0] / output_scale))
    common = (pointer(source, C.c_int8), pointer(weights, C.c_int8), pointer(bias, C.c_int32))
    
    # Output storage
    ours = np.empty(p.batches * p.output_C, np.int8)
    tflite = np.empty_like(ours)

    # Run
    OURS.fully_connected_s8(
        *common, multiplier, shift, pointer(ours, C.c_int8), C.byref(p)
    )
    TFLITE.tflite_ref_fully_connected_s8(
        *common, C.c_float(input_scale), C.c_float(output_scale),
        pointer(weight_scales, C.c_float), pointer(tflite, C.c_int8), C.byref(p)
    )
    byte_exact("FULLY_CONNECTED", ours, tflite)


def test_softmax():
    # Input Preparation
    depth = 17
    source = np.full((3, depth), -128, np.int8)
    source[0] = corner(depth)
    source[1, depth // 2] = 127        # one dominant class
    source[2, depth // 3] = 127        # two equally dominant classes
    source[2, 2 * depth // 3] = 127
    source = source.reshape(-1)

    input_scale = 0.09174982
    multiplier, left_shift = quantize_multiplier(input_scale * (1 << 26))
    diff_min = -math.floor(31.0 * (1 << 26) / (1 << left_shift))
    parameters = (3, depth, multiplier, left_shift, diff_min)

    # Output storage
    ours = np.empty_like(source)
    tflite = np.empty_like(source)

    # Run
    OURS.softmax_s8(pointer(source, C.c_int8), pointer(ours, C.c_int8), *parameters)
    TFLITE.tflite_ref_softmax_s8(pointer(source, C.c_int8), pointer(tflite, C.c_int8), *parameters)
    byte_exact("SOFTMAX corners + one peak + two peaks", ours, tflite)


def check_convolution(name, params, kernel, reference, *, adjusted_bias=False, unaligned=False):
    depthwise = isinstance(params, DepthwiseConv2DParams)
    source = corner(params.batches * params.input_H * params.input_W * params.input_C)
    if unaligned:
        storage = np.empty(source.size + 1, np.int8)
        source, original = storage[1:], source
        source[:] = original
        assert source.ctypes.data % 8 != 0
    filter_channels = 1 if depthwise else params.filter_input_C
    weights = corner(params.filter_H * params.filter_W * params.output_C * filter_channels, reverse=True)
    bias = np.arange(params.output_C, dtype=np.int32) * 101 - 253
    scales = [quantize_multiplier(scale) for scale in np.resize([0.03125, 0.5, 1.25, 0.25], params.output_C)]
    multipliers = np.array([value[0] for value in scales], np.int32)
    shifts = np.array([value[1] for value in scales], np.int32)
    ours_params = type(params).from_buffer_copy(params)
    ours_bias = bias
    if adjusted_bias:
        # Generated 1×1 data folds the input offset into bias. The reference
        # still receives the original offset and bias.
        sums = weights.reshape(params.output_C, -1).sum(axis=1, dtype=np.int64)
        ours_bias = (bias + params.input_offset * sums).astype(np.int32)
        ours_params.input_offset = 0
    expected = np.empty(params.batches * params.output_H * params.output_W * params.output_C, np.int8)
    output = np.empty_like(expected)
    for function, layer_bias, layer_params, result in (
        (kernel, ours_bias, ours_params, output), (reference, bias, params, expected),
    ):
        function(pointer(source, C.c_int8), pointer(weights, C.c_int8), pointer(layer_bias, C.c_int32),
                 pointer(multipliers, C.c_int32), pointer(shifts, C.c_int32),
                 pointer(result, C.c_int8), C.byref(layer_params))
    byte_exact(name, output, expected)


def test_conv_tiles(clip):
    kernel = OURS.conv2d_s8_xclip8 if clip else OURS.conv2d_s8
    reference = TFLITE.tflite_ref_conv2d_s8
    for misaligned in (False, True):
        # Odd width covers 4×2 and the final 4×1. An unaligned input
        # takes the general path even when the offline bias was adjusted.
        params = Conv2DParams(1, 2, 3, 8, 1, 1, 8, 2, 3, 8,
                              1, 1, 1, 1, 0, 0, 11, -3, -128, 127)
        label = "unaligned fallback" if misaligned else "4×2 + 4×1"
        check_convolution(f"CONV_2D 1×1 {label} (clip={clip})", params, kernel, reference,
                          adjusted_bias=True, unaligned=misaligned)
    # A grouped 3×3 filter also exercises the odd channel tail in the general path.
    params = Conv2DParams(1, 4, 5, 4, 3, 3, 2, 4, 5, 6,
                          1, 1, 1, 1, 1, 1, -5, 3, -128, 127)
    check_convolution(f"CONV_2D grouped 3×3 (clip={clip})", params, kernel, reference)


def test_depthwise_tiles(clip):
    kernel = OURS.depthwise_conv2d_s8_xclip8 if clip else OURS.depthwise_conv2d_s8
    reference = TFLITE.tflite_ref_depthwise_conv2d_s8
    cases = (
        ("3×3 stride 1", DepthwiseConv2DParams(1, 4, 5, 4, 3, 3, 4, 5, 4, 1,
                                                 1, 1, 1, 1, 1, 1, 11, -5, -128, 127)),
        ("5×5 stride 2", DepthwiseConv2DParams(1, 5, 6, 8, 5, 5, 3, 3, 8, 1,
                                                 2, 2, 1, 1, 2, 2, 128, 7, -128, 127)),
        ("depth-multiplier fallback", DepthwiseConv2DParams(1, 4, 4, 4, 3, 3, 4, 4, 8, 2,
                                                              1, 1, 1, 1, 1, 1, -7, 3, -128, 127)),
    )
    for name, params in cases:
        check_convolution(f"DEPTHWISE_CONV_2D {name} (clip={clip})", params, kernel, reference)


def main():
    global OURS, TFLITE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", default="b0", choices=("b0", "b1", "b2", "b3"))
    parser.add_argument("--library-dir", type=Path)
    args = parser.parse_args()
    libraries = args.library_dir or ROOT / "build_manual/host" / args.version
    OURS = C.CDLL(str(libraries / "libca_kernels.so"))
    TFLITE = C.CDLL(str(libraries / "libtflite_reference.so"))
    test_quantize()
    test_conv2d()
    test_depthwise_conv2d()
    test_add()
    test_average_pool2d()
    test_fully_connected()
    test_softmax()
    if args.version in ("b1", "b2", "b3"):
        test_conv_tiles(clip=False)
    if args.version in ("b2", "b3"):
        test_depthwise_tiles(clip=False)
    if args.version == "b3":
        test_conv_tiles(clip=True)
        test_depthwise_tiles(clip=True)
    print(f"{args.version.upper()}: all tested kernels are byte-exact with TFLite C++ reference kernels.")


if __name__ == "__main__":
    main()
