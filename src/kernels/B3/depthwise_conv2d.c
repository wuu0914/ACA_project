#include "ca_kernels.h"

#include "xload_pinc.h"
#include "xq31round.h"
#include "xshrround.h"

#if defined(CVW_B3_XCLIP8)
#include "xclip8_kernels.h"
#include "xclip8.h"
#endif

static int32_t clamp(int32_t value, int32_t low, int32_t high) {
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

static inline __attribute__((always_inline))
int8_t requantize(int32_t acc, int output_c,
                  const int32_t *output_multipliers,
                  const int32_t *output_shifts,
                  const DepthwiseConv2DParams *p) {
  const int32_t multiplier = output_multipliers[output_c];
  const int32_t shift = output_shifts[output_c];

  int32_t scaled;
  int32_t offset;
  if (__builtin_expect(shift < 0, 1)) {
    const int64_t product = (int64_t)acc * multiplier;
    const int32_t q31 = xq31round_with_offset(product, &p->output_offset, &offset);
    scaled = xshrround(q31, shift);
  } else {
    // Zero shift scales by one. A positive shift must still fit in INT32.
    const int32_t shifted = acc * (INT32_C(1) << shift);
    scaled = xq31round_with_offset((int64_t)shifted * multiplier, &p->output_offset, &offset);
  }
  const int32_t biased = scaled + offset;

#if defined(CVW_B3_XCLIP8)
  return (int8_t)xclip8(biased);
#else
  return (int8_t)clamp(biased, p->activation_min, p->activation_max);
#endif
}

/*  Depthwise fast path: 
    Methods:
      1. Calculate as outer as posiible
      2. No recalculation and use walking pointer 
      3. Deplete the registers by using 4x1 tile
*/
static inline __attribute__((always_inline))
void depthwise_conv2d_4_s8(const int8_t *input,
                                  const int8_t *filter,
                                  const int32_t *bias,
                                  const int32_t *output_multipliers,
                                  const int32_t *output_shifts,
                                  int8_t *output,
                                  const DepthwiseConv2DParams *p, int channels) {

  // Precalculate sizes. This path has one output channel per input channel.
  const int input_offset = p->input_offset;
  const int input_H = p->input_H;
  const int input_W = p->input_W;
  const int filter_H = p->filter_H;
  const int filter_W = p->filter_W;
  const int output_H = p->output_H;
  const int output_W = p->output_W;
  const int stride_H = p->stride_H;
  const int stride_W = p->stride_W;
  const int pad_H = p->pad_H;
  const int pad_W = p->pad_W;
  const int64_t input_y_size = (int64_t)input_W * channels;
  const int64_t input_batch_size = input_H * input_y_size;
  const int64_t weight_y_size = (int64_t)filter_W * channels;
  const int64_t output_y_size = (int64_t)output_W * channels;
  const int64_t output_batch_size = output_H * output_y_size;

  for (int batch = 0; batch < p->batches; ++batch) {
    const int64_t input_idx_b = batch * input_batch_size;
    const int64_t output_idx_b = batch * output_batch_size;

    for (int output_y = 0; output_y < output_H; ++output_y) {
      // Dilation is one. Clip the filter rows once for this output row.
      const int input_y_origin = output_y * stride_H - pad_H;
      const int filter_y_start = clamp(-input_y_origin, 0, filter_H);
      const int filter_y_end = clamp(input_H - input_y_origin, 0, filter_H);
      const int valid_filter_H = filter_y_end - filter_y_start;
      const int64_t input_idx_by = input_idx_b + (input_y_origin + filter_y_start) * input_y_size;
      const int64_t weight_idx_y = filter_y_start * weight_y_size;
      const int64_t output_idx_by = output_idx_b + output_y * output_y_size;
      int8_t *output_addr_byx = output + output_idx_by;
      int input_x_origin = -pad_W;

      for (int output_x = 0; output_x < output_W; ++output_x) {
        // All channel tiles share these bounds and first-tap offsets.
        const int filter_x_start = clamp(-input_x_origin, 0, filter_W);
        const int filter_x_end = clamp(input_W - input_x_origin, 0, filter_W);
        const int valid_filter_W = filter_x_end - filter_x_start;
        const int filter_rows = valid_filter_W > 0 ? valid_filter_H : 0;
        const int64_t input_idx_byx = input_idx_by + (int64_t)(input_x_origin + filter_x_start) * channels;
        const int64_t weight_idx_yx = weight_idx_y + (int64_t)filter_x_start * channels;
        const int64_t filter_span = (int64_t)valid_filter_W * channels;

        for (int output_c = 0; output_c < channels; output_c += 4) {

          // Start each 32-bit accumulator with its channel bias.
          uint32_t acc0 = bias == 0 ? 0 : (uint32_t)bias[output_c + 0];
          uint32_t acc1 = bias == 0 ? 0 : (uint32_t)bias[output_c + 1];
          uint32_t acc2 = bias == 0 ? 0 : (uint32_t)bias[output_c + 2];
          uint32_t acc3 = bias == 0 ? 0 : (uint32_t)bias[output_c + 3];

          int64_t input_idx_row = input_idx_byx + output_c;
          int64_t weight_idx_row = weight_idx_yx + output_c;

          for (int filter_y = 0; filter_y < filter_rows; ++filter_y) {
            // The walking addresses point to lane 0 of each tap.
            // Keep the addresses as integers because the last update can pass the tensor end.
            uintptr_t input_addr = (uintptr_t)(input + input_idx_row);
            uintptr_t weight_addr = (uintptr_t)(filter + weight_idx_row);
            const uintptr_t weight_end = weight_addr + (uintptr_t)filter_span;

            while (weight_addr != weight_end) {
              const int8_t *input_tap = (const int8_t *)input_addr;
              const int8_t *weight_tap = (const int8_t *)weight_addr;

              const int32_t input1 = (int32_t)input_tap[1] + input_offset;
              const int32_t input2 = (int32_t)input_tap[2] + input_offset;
              const int32_t weight1 = (int32_t)weight_tap[1];
              const int32_t weight2 = (int32_t)weight_tap[2];
              const int32_t dot1 = input1 * weight1;
              const int32_t dot2 = input2 * weight2;
              acc1 += (uint32_t)dot1;

              // Load the remaining offset lane before advancing to the next tap.
              const int32_t input3 = (int32_t)input_tap[3] + input_offset;
              const int32_t input0 = xlb_pinc(&input_addr, channels) + input_offset;
              const int32_t weight3 = (int32_t)weight_tap[3];
              const int32_t weight0 = xlb_pinc(&weight_addr, channels);
              const int32_t dot3 = input3 * weight3;
              const int32_t dot0 = input0 * weight0;
              acc3 += (uint32_t)dot3;
              acc2 += (uint32_t)dot2;
              acc0 += (uint32_t)dot0;
            }

            input_idx_row += input_y_size;
            weight_idx_row += weight_y_size;
          }

          output_addr_byx[output_c + 0] = requantize((int32_t)acc0, output_c + 0, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 1] = requantize((int32_t)acc1, output_c + 1, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 2] = requantize((int32_t)acc2, output_c + 2, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 3] = requantize((int32_t)acc3, output_c + 3, output_multipliers, output_shifts, p);
        }

        input_x_origin += stride_W;
        output_addr_byx += channels;
      }
    }
  }
}

/*
 * B0 scalar fallback
 *
 * Depth multiplier, dilation and channel-tail cases keep the original dataflow.
 * This path also documents the general mapping from one input channel to one
 * or more output channels.
 */
static void depthwise_conv2d_scalar_s8(
    const int8_t *input,
    const int8_t *filter,
    const int32_t *bias,
    const int32_t *output_multipliers,
    const int32_t *output_shifts,
    int8_t *output,
    const DepthwiseConv2DParams *p) {
  for (int batch = 0; batch < p->batches; ++batch) {
    for (int output_y = 0; output_y < p->output_H; ++output_y) {
      const int input_y_origin = output_y * p->stride_H - p->pad_H;
      for (int output_x = 0; output_x < p->output_W; ++output_x) {
        const int input_x_origin = output_x * p->stride_W - p->pad_W;
        for (int input_c = 0; input_c < p->input_C; ++input_c) {
          for (int depth_multiplier_index = 0; depth_multiplier_index < p->depth_multiplier; ++depth_multiplier_index) {
            const int output_c = input_c * p->depth_multiplier + depth_multiplier_index;
            int32_t acc = 0;
            for (int filter_y = 0; filter_y < p->filter_H; ++filter_y) {
              const int input_y = input_y_origin + filter_y * p->dilation_H;
              if (input_y < 0 || input_y >= p->input_H) continue;

              for (int filter_x = 0; filter_x < p->filter_W; ++filter_x) {
                const int input_x = input_x_origin + filter_x * p->dilation_W;
                if (input_x < 0 || input_x >= p->input_W) continue;
                const int input_index = ((batch * p->input_H + input_y) * p->input_W + input_x) * p->input_C + input_c;
                const int filter_index = (filter_y * p->filter_W + filter_x) * p->output_C + output_c;

                acc += (int32_t)filter[filter_index] * ((int32_t)input[input_index] + p->input_offset);
              }
            }

            if (bias != 0) acc += bias[output_c];

            const int output_index = ((batch * p->output_H + output_y) * p->output_W + output_x) * p->output_C + output_c;
            output[output_index] = requantize(acc, output_c, output_multipliers, output_shifts, p);
          }
        }
      }
    }
  }
}

#if defined(CVW_B3_XCLIP8)
void depthwise_conv2d_s8_xclip8(const int8_t *input,
#else
void depthwise_conv2d_s8(const int8_t *input,
#endif
                         const int8_t *filter,
                         const int32_t *bias,
                         const int32_t *output_multipliers,
                         const int32_t *output_shifts,
                         int8_t *output,
                         const DepthwiseConv2DParams *p) {
  /* B2 implementation: every model DepthwiseConv2D satisfies this contract. */
  const int use_b2 = p->depth_multiplier == 1
                     && p->dilation_H == 1
                     && p->dilation_W == 1
                     && p->output_C == p->input_C
                     && (p->output_C & 3) == 0;

  if (!use_b2) {
    depthwise_conv2d_scalar_s8(input, filter, bias, output_multipliers, output_shifts, output, p);
    return;
  }

#if defined(__riscv_xlb_pinc)
  // Specialize the tap loop for the model channel counts.
  switch (p->input_C) {
    case 32:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 32);
      return;
    case 96:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 96);
      return;
    case 144:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 144);
      return;
    case 240:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 240);
      return;
    case 480:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 480);
      return;
    case 672:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 672);
      return;
    case 1152:
      depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, 1152);
      return;
  }
#endif
  depthwise_conv2d_4_s8(input, filter, bias, output_multipliers, output_shifts, output, p, p->input_C);
}
