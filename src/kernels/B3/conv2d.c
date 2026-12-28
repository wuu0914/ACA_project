#include "ca_kernels.h"

#include <stdint.h>

#include "xload_pinc.h"
#include "xq31round.h"
#include "xqmac8.h"
#include "xshrround.h"

#if defined(CVW_B3_XCLIP8)
#include "xclip8_kernels.h"
#include "xclip8.h"
#endif

#if !defined(CVW_B3_XCLIP8)
static int32_t clamp(int32_t value, int32_t low, int32_t high) {
  if (value < low) return low;
  if (value > high) return high;
  return value;
}
#endif

static inline __attribute__((always_inline))
int8_t requantize(int32_t acc, int output_c,
                  const int32_t *output_multipliers,
                  const int32_t *output_shifts,
                  const Conv2DParams *p) {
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
    // 故意用 __asm__ 把 lw 綁在 xq31round 前，減少 stall cycles
    scaled = xq31round_with_offset((int64_t)shifted * multiplier, &p->output_offset, &offset);
  }
  const int32_t biased = scaled + offset;

#if defined(CVW_B3_XCLIP8)
  return (int8_t)xclip8(biased);
#else
  return (int8_t)clamp(biased, p->activation_min, p->activation_max);
#endif
}

static inline __attribute__((always_inline))
void requantize_pair(int32_t acc0, int32_t acc1, int channel,
                     const int32_t *multipliers, const int32_t *shifts,
                     const Conv2DParams *p, int8_t *out0, int8_t *out1) {
  const int32_t shift = shifts[channel];
  if (shift >= 0) {
    *out0 = requantize(acc0, channel, multipliers, shifts, p);
    *out1 = requantize(acc1, channel, multipliers, shifts, p);
    return;
  }

  const int32_t multiplier = multipliers[channel];
  const int64_t product0 = (int64_t)acc0 * multiplier;
  const int64_t product1 = (int64_t)acc1 * multiplier;
  int32_t q31_0, q31_1;
#if defined(CVW_B3_ROUND_INSN) && defined(__riscv) && __riscv_xlen == 64
  // Make both products available before rounding the two pixels.
  __asm__(".insn r 0x0b, 4, 0, %[q31_0], %[product0], x0\n\t"
          ".insn r 0x0b, 4, 0, %[q31_1], %[product1], x0"
          : [q31_0] "=&r"(q31_0), [q31_1] "=r"(q31_1)
          : [product0] "r"(product0), [product1] "r"(product1));
#else
  q31_0 = xq31round(product0);
  q31_1 = xq31round(product1);
#endif
  const int32_t biased0 = xshrround(q31_0, shift) + p->output_offset;
  const int32_t biased1 = xshrround(q31_1, shift) + p->output_offset;
#if defined(CVW_B3_XCLIP8)
  *out0 = (int8_t)xclip8(biased0);
  *out1 = (int8_t)xclip8(biased1);
#else
  *out0 = (int8_t)clamp(biased0, p->activation_min, p->activation_max);
  *out1 = (int8_t)clamp(biased1, p->activation_min, p->activation_max);
#endif
}

/*  1x1 filter fast path 
    Methods:
      1. Calculate as outer as posiible
      2. No recalculation and use walking pointer 
      3. Fast inner loop and deplete the registers
*/
static void conv_fast_s8(const int8_t *input,
                        const int8_t *filter,
                        const int32_t *adjusted_bias,
                        const int32_t *output_multipliers,
                        const int32_t *output_shifts,
                        int8_t *output,
                        const Conv2DParams *p) {

  // Precalculate sizes
  const int input_y_size = p->input_W * p->input_C;
  const int input_batch_size = p->input_H * input_y_size;
  const int output_y_size = p->output_W * p->output_C;
  const int output_batch_size = p->output_H * output_y_size;

  // The step between two neighbor pixels
  const int input_neighbor_step = p->stride_W * p->input_C;     

  for (int batch = 0; batch < p->batches; ++batch) {
    const int input_idx_b = batch * input_batch_size;       // input index base on batch
    const int output_idx_b = batch * output_batch_size;     // output index base on batch

    for (int output_y = 0; output_y < p->output_H; ++output_y) {
      const int input_idx_by = input_idx_b + output_y * p->stride_H * input_y_size;   // input index base on batch & y
      const int output_idx_by = output_idx_b + output_y * output_y_size;              // output index base on batch & y

      /* 4x2 per tile: Process two neighboring output pixels in the same row and 4 output channels. */
      int output_x = 0;
      for (; output_x + 1 < p->output_W; output_x += 2) {
        const int input_x = output_x * p->stride_W;         

        // Prepare base addresses of this b, y, x for the two neighboring pixels.
        const int input_idx_byx = input_idx_by + input_x * p->input_C;      // input index base on batch & y & x
        const int8_t *input_addr_byx0 = input + input_idx_byx;              // input address base on batch & y & x
        const int8_t *input_addr_byx1 = input_addr_byx0 + input_neighbor_step;      // neighbor pixel
        const int8_t *input_byxc_end = input_addr_byx0 + p->input_C;        // input end address of this pixel

        const int output_idx_byx = output_idx_by + output_x * p->output_C;  // output index base on batch & y & x
        int8_t *output_addr_byx0 = output + output_idx_byx;                 // output address base on batch & y & x
        int8_t *output_addr_byx1 = output_addr_byx0 + p->output_C;          // neighbor pixel

        for (int output_c = 0; output_c < p->output_C; output_c += 4) {
          
          // The start weight address of this input channel (1x1 filter has no x and y dimension)
          const int8_t *weight_addr0 = filter + output_c * p->filter_input_C;    
          const int8_t *weight_addr1 = weight_addr0 + p->filter_input_C;
          const int8_t *weight_addr2 = weight_addr1 + p->filter_input_C;
          const int8_t *weight_addr3 = weight_addr2 + p->filter_input_C;

          // The start input address of this channel
          const int8_t *input_addr0 = input_addr_byx0;
          const int8_t *input_addr1 = input_addr_byx1;

          // Both pixels use the same adjusted bias.
          uint32_t acc00 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 0];
          uint32_t acc01 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 1];
          uint32_t acc02 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 2];
          uint32_t acc03 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 3];
          uint32_t acc10 = acc00;
          uint32_t acc11 = acc01;
          uint32_t acc12 = acc02;
          uint32_t acc13 = acc03;

          /* 4x2 inner loop 
            (The orders are intentionally arranged to reduce register pressure & future stalls)
            
             Resource usage per iteration:
                Input addrs	2
                Weight addrs	4
                Loop Termination（input_end）	1
                Packed Inputs	2
                Packed Weights（分批載入）	2
                Dot Product Results	2
                Accumulators	8
                Total	21
          */
          while (input_addr0 != input_byxc_end) {
            const uint64_t packed_input0 = xld_pinc(&input_addr0, 8);
            const uint64_t packed_input1 = xld_pinc(&input_addr1, 8);

            const uint64_t packed_weight0 = xld_pinc(&weight_addr0, 8);
            const uint64_t packed_weight1 = xld_pinc(&weight_addr1, 8);
            const int32_t dot00 = xqmac8(packed_input0, packed_weight0);
            const int32_t dot10 = xqmac8(packed_input1, packed_weight0);
            acc00 += (uint32_t)dot00;
            acc10 += (uint32_t)dot10;
            const int32_t dot01 = xqmac8(packed_input0, packed_weight1);
            const int32_t dot11 = xqmac8(packed_input1, packed_weight1);
            acc01 += (uint32_t)dot01;
            acc11 += (uint32_t)dot11;

            const uint64_t packed_weight2 = xld_pinc(&weight_addr2, 8);
            const uint64_t packed_weight3 = xld_pinc(&weight_addr3, 8);
            const int32_t dot02 = xqmac8(packed_input0, packed_weight2);
            const int32_t dot12 = xqmac8(packed_input1, packed_weight2);
            acc02 += (uint32_t)dot02;
            acc12 += (uint32_t)dot12;
            const int32_t dot03 = xqmac8(packed_input0, packed_weight3);
            const int32_t dot13 = xqmac8(packed_input1, packed_weight3);
            acc03 += (uint32_t)dot03;
            acc13 += (uint32_t)dot13;
          }

          requantize_pair((int32_t)acc00, (int32_t)acc10, output_c + 0,
                          output_multipliers, output_shifts, p,
                          &output_addr_byx0[output_c + 0], &output_addr_byx1[output_c + 0]);
          requantize_pair((int32_t)acc01, (int32_t)acc11, output_c + 1,
                          output_multipliers, output_shifts, p,
                          &output_addr_byx0[output_c + 1], &output_addr_byx1[output_c + 1]);
          requantize_pair((int32_t)acc02, (int32_t)acc12, output_c + 2,
                          output_multipliers, output_shifts, p,
                          &output_addr_byx0[output_c + 2], &output_addr_byx1[output_c + 2]);
          requantize_pair((int32_t)acc03, (int32_t)acc13, output_c + 3,
                          output_multipliers, output_shifts, p,
                          &output_addr_byx0[output_c + 3], &output_addr_byx1[output_c + 3]);
        }
      }

      /* 4x1 per tile: Process the last pixel of an odd-width row and 4 output channels. */
      for (; output_x < p->output_W; ++output_x) {
        const int input_x = output_x * p->stride_W;

        // Prepare base addresses of this b, y, x for the last pixel.
        const int input_idx_byx = input_idx_by + input_x * p->input_C;      // input index base on batch & y & x
        const int8_t *input_addr_byx = input + input_idx_byx;               // input address base on batch & y & x
        const int8_t *input_byxc_end = input_addr_byx + p->input_C;         // input end address of this pixel

        const int output_idx_byx = output_idx_by + output_x * p->output_C;  // output index base on batch & y & x
        int8_t *output_addr_byx = output + output_idx_byx;                  // output address base on batch & y & x

        for (int output_c = 0; output_c < p->output_C; output_c += 4) {

          // The start weight address of this input channel (1x1 filter has no x and y dimension)
          const int8_t *weight_addr0 = filter + output_c * p->filter_input_C;
          const int8_t *weight_addr1 = weight_addr0 + p->filter_input_C;
          const int8_t *weight_addr2 = weight_addr1 + p->filter_input_C;
          const int8_t *weight_addr3 = weight_addr2 + p->filter_input_C;

          // The start input address of this channel
          const int8_t *input_addr = input_addr_byx;

          // Initialize each accumulator with its adjusted bias.
          uint32_t acc0 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 0];
          uint32_t acc1 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 1];
          uint32_t acc2 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 2];
          uint32_t acc3 = adjusted_bias == 0 ? 0 : adjusted_bias[output_c + 3];

          /* 4x1 inner loop
            (The orders are intentionally arranged to reduce register pressure & future stalls)

             Resource usage per iteration:
                Input addrs	1
                Weight addrs	4
                Loop Termination（input_byxc_end）	1
                Packed Inputs	1
                Packed Weights（分批載入）	2
                Dot Product Results	2
                Accumulators	4
                Total	15
          */
          while (input_addr != input_byxc_end) {
            const uint64_t packed_input = xld_pinc(&input_addr, 8);

            const uint64_t packed_weight0 = xld_pinc(&weight_addr0, 8);
            const uint64_t packed_weight1 = xld_pinc(&weight_addr1, 8);
            const int32_t dot0 = xqmac8(packed_input, packed_weight0);
            const int32_t dot1 = xqmac8(packed_input, packed_weight1);
            acc0 += (uint32_t)dot0;
            acc1 += (uint32_t)dot1;

            const uint64_t packed_weight2 = xld_pinc(&weight_addr2, 8);
            const uint64_t packed_weight3 = xld_pinc(&weight_addr3, 8);
            const int32_t dot2 = xqmac8(packed_input, packed_weight2);
            const int32_t dot3 = xqmac8(packed_input, packed_weight3);
            acc2 += (uint32_t)dot2;
            acc3 += (uint32_t)dot3;
          }

          output_addr_byx[output_c + 0] = requantize((int32_t)acc0, output_c + 0, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 1] = requantize((int32_t)acc1, output_c + 1, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 2] = requantize((int32_t)acc2, output_c + 2, output_multipliers, output_shifts, p);
          output_addr_byx[output_c + 3] = requantize((int32_t)acc3, output_c + 3, output_multipliers, output_shifts, p);
        }
      }
    }
  }
}

/*  General Conv
    Methods:
      1. Calculate as outer as posiible
      2. No recalculation and use walking pointer 
      3. Deplete the registers
*/
__attribute__((noinline))
static void conv_s8(const int8_t *input,
                    const int8_t *filter,
                    const int32_t *bias,
                    const int32_t *output_multipliers,
                    const int32_t *output_shifts,
                    int8_t *output,
                    const Conv2DParams *p) {

  // Precalculate sizes
  const int64_t input_y_size = (int64_t)p->input_W * p->input_C;
  const int64_t input_batch_size = p->input_H * input_y_size;
  const int64_t filter_y_size = (int64_t)p->filter_W * p->filter_input_C;
  const int64_t filter_oc_size = p->filter_H * filter_y_size;        
  const int64_t output_y_size = (int64_t)p->output_W * p->output_C;
  const int64_t output_batch_size = p->output_H * output_y_size;

  // Consider group convolution & dilation.
  const int groups = p->input_C / p->filter_input_C;
  const int output_C_per_group = p->output_C / groups;
  const int64_t input_y_step = (int64_t)p->dilation_H * input_y_size;
  const int64_t input_x_step = (int64_t)p->dilation_W * p->input_C;

  // Round down within each group for the 4x1 and 2x1 tiles.
  const int output_C_tiled = (output_C_per_group >> 2) << 2;
  const int output_C_paired = (output_C_per_group >> 1) << 1;

  for (int batch = 0; batch < p->batches; ++batch) {
    const int64_t input_idx_b = batch * input_batch_size;    // input index base on batch
    const int64_t output_idx_b = batch * output_batch_size;   // output index base on batch

    for (int output_y = 0; output_y < p->output_H; ++output_y) {
      const int64_t input_y_origin = (int64_t)output_y * p->stride_H - p->pad_H;

      // Get the valid filter y range. Skip taps outside the input image.
      int filter_y_start = 0;
      int filter_y_end = p->filter_H;
      while (filter_y_start < filter_y_end && input_y_origin + (int64_t)filter_y_start * p->dilation_H < 0) {
        ++filter_y_start;
      }
      while (filter_y_start < filter_y_end && input_y_origin + (int64_t)(filter_y_end - 1) * p->dilation_H >= p->input_H) {
        --filter_y_end;
      }

      // Prepare base indexes for this b, y. Start at the first valid filter row.
      const int64_t input_y_start = input_y_origin + (int64_t)filter_y_start * p->dilation_H;
      const int64_t input_idx_by = input_idx_b + input_y_start * input_y_size;
      const int64_t weight_idx_y = filter_y_start * filter_y_size;

      const int64_t output_idx_by = output_idx_b + output_y * output_y_size;
      int8_t *output_addr_byx = output + output_idx_by;         // first output pixel of this row

      for (int output_x = 0; output_x < p->output_W; ++output_x) {
        const int64_t input_x_origin = (int64_t)output_x * p->stride_W - p->pad_W;

        // Get the valid filter x range.
        int filter_x_start = 0;
        int filter_x_end = p->filter_W;
        while (filter_x_start < filter_x_end && input_x_origin + (int64_t)filter_x_start * p->dilation_W < 0) {
          ++filter_x_start;
        }
        while (filter_x_start < filter_x_end && input_x_origin + (int64_t)(filter_x_end - 1) * p->dilation_W >= p->input_W) {
          --filter_x_end;
        }

        // Prepare offsets for the first valid filter column.
        const int64_t input_x_start = input_x_origin + (int64_t)filter_x_start * p->dilation_W;
        const int64_t input_idx_x = input_x_start * p->input_C;
        const int64_t weight_idx_x = (int64_t)filter_x_start * p->filter_input_C;

        const int8_t *weight_idx_o = filter;                  // first output channel of this pixel

        int output_c = 0;
        for (int group = 0; group < groups; ++group) {
          const int64_t input_idx_xg = input_idx_x + group * p->filter_input_C;
          const int output_c_tile_end = output_c + output_C_tiled;
          const int output_c_pair_end = output_c + output_C_paired;
          const int output_c_end = output_c + output_C_per_group;

          // 4x1 tile: Four output channels in the same group read the same input.
          for (; output_c < output_c_tile_end; output_c += 4) {

            // Prepare the starting weight addresses for all four output channels.
            const int8_t *weight_addr_oy0 = weight_idx_o + weight_idx_y;
            const int8_t *weight_addr_oy1 = weight_addr_oy0 + filter_oc_size;
            const int8_t *weight_addr_oy2 = weight_addr_oy1 + filter_oc_size;
            const int8_t *weight_addr_oy3 = weight_addr_oy2 + filter_oc_size;
            int64_t input_idx_by_tap = input_idx_by;

            int32_t acc0 = 0;
            int32_t acc1 = 0;
            int32_t acc2 = 0;
            int32_t acc3 = 0;

            for (int filter_y = filter_y_start; filter_y < filter_y_end;
                 ++filter_y, input_idx_by_tap += input_y_step,
                 weight_addr_oy0 += filter_y_size, weight_addr_oy1 += filter_y_size,
                 weight_addr_oy2 += filter_y_size, weight_addr_oy3 += filter_y_size) {
              const int8_t *input_addr_by = input + input_idx_by_tap;
              const int8_t *weight_addr_oyx0 = weight_addr_oy0 + weight_idx_x;
              const int8_t *weight_addr_oyx1 = weight_addr_oy1 + weight_idx_x;
              const int8_t *weight_addr_oyx2 = weight_addr_oy2 + weight_idx_x;
              const int8_t *weight_addr_oyx3 = weight_addr_oy3 + weight_idx_x;
              int64_t input_idx_xg_tap = input_idx_xg;

              for (int filter_x = filter_x_start; filter_x < filter_x_end;
                   ++filter_x, input_idx_xg_tap += input_x_step,
                   weight_addr_oyx0 += p->filter_input_C, weight_addr_oyx1 += p->filter_input_C,
                   weight_addr_oyx2 += p->filter_input_C, weight_addr_oyx3 += p->filter_input_C) {

                // Prepare start addresses for this tap and walk the group's input channels.
                const int8_t *input_addr = input_addr_by + input_idx_xg_tap;
                const int8_t *input_byxc_end = input_addr + p->filter_input_C;
                const int8_t *weight_addr0 = weight_addr_oyx0;
                const int8_t *weight_addr1 = weight_addr_oyx1;
                const int8_t *weight_addr2 = weight_addr_oyx2;
                const int8_t *weight_addr3 = weight_addr_oyx3;

                /* 4x1 inner loop
                   Resource usage per iteration (MAC loop only):
                      Input addr                 1
                      Weight addrs               4
                      Loop termination           1
                      Input offset               1
                      Adjusted input             1
                      Weight / product temps     2
                      Accumulators               4
                      Total                      14
                */
                while (input_addr != input_byxc_end) {
                  const int32_t input_q = (int32_t)*input_addr + p->input_offset;
                  acc0 += (int32_t)*weight_addr0 * input_q;
                  acc1 += (int32_t)*weight_addr1 * input_q;
                  acc2 += (int32_t)*weight_addr2 * input_q;
                  acc3 += (int32_t)*weight_addr3 * input_q;
                  ++input_addr;
                  ++weight_addr0;
                  ++weight_addr1;
                  ++weight_addr2;
                  ++weight_addr3;
                }
              }
            }

            if (bias != 0) {
              acc0 += bias[output_c + 0];
              acc1 += bias[output_c + 1];
              acc2 += bias[output_c + 2];
              acc3 += bias[output_c + 3];
            }

            output_addr_byx[output_c + 0] = requantize(acc0, output_c + 0, output_multipliers, output_shifts, p);
            output_addr_byx[output_c + 1] = requantize(acc1, output_c + 1, output_multipliers, output_shifts, p);
            output_addr_byx[output_c + 2] = requantize(acc2, output_c + 2, output_multipliers, output_shifts, p);
            output_addr_byx[output_c + 3] = requantize(acc3, output_c + 3, output_multipliers, output_shifts, p);
            weight_idx_o += 4 * filter_oc_size;
          }

          // 2x1 tile: Two output channels in the same group read the same input.
          for (; output_c < output_c_pair_end; output_c += 2) {

            // Prepare the starting weight addresses for both output channels.
            const int8_t *weight_addr_oy0 = weight_idx_o + weight_idx_y;
            const int8_t *weight_addr_oy1 = weight_addr_oy0 + filter_oc_size;
            int64_t input_idx_by_tap = input_idx_by;

            int32_t acc0 = 0;
            int32_t acc1 = 0;

            for (int filter_y = filter_y_start; filter_y < filter_y_end;
                 ++filter_y, input_idx_by_tap += input_y_step,
                 weight_addr_oy0 += filter_y_size, weight_addr_oy1 += filter_y_size) {
              const int8_t *input_addr_by = input + input_idx_by_tap;
              const int8_t *weight_addr_oyx0 = weight_addr_oy0 + weight_idx_x;
              const int8_t *weight_addr_oyx1 = weight_addr_oy1 + weight_idx_x;
              int64_t input_idx_xg_tap = input_idx_xg;

              for (int filter_x = filter_x_start; filter_x < filter_x_end;
                   ++filter_x, input_idx_xg_tap += input_x_step,
                   weight_addr_oyx0 += p->filter_input_C, weight_addr_oyx1 += p->filter_input_C) {

                // Prepare start addresses for this tap and walk the group's input channels.
                const int8_t *input_addr = input_addr_by + input_idx_xg_tap;
                const int8_t *input_byxc_end = input_addr + p->filter_input_C;
                const int8_t *weight_addr0 = weight_addr_oyx0;
                const int8_t *weight_addr1 = weight_addr_oyx1;

                /* 2x1 inner loop
                   Resource usage per iteration (MAC loop only):
                      Input addr                 1
                      Weight addrs               2
                      Loop termination           1
                      Input offset               1
                      Adjusted input             1
                      Weight / product temps     1
                      Accumulators               2
                      Total                      9
                */
                while (input_addr != input_byxc_end) {
                  const int32_t input_q = (int32_t)*input_addr + p->input_offset;
                  acc0 += (int32_t)*weight_addr0 * input_q;
                  acc1 += (int32_t)*weight_addr1 * input_q;
                  ++input_addr;
                  ++weight_addr0;
                  ++weight_addr1;
                }
              }
            }

            if (bias != 0) {
              acc0 += bias[output_c + 0];
              acc1 += bias[output_c + 1];
            }

            output_addr_byx[output_c + 0] = requantize(acc0, output_c + 0, output_multipliers, output_shifts, p);
            output_addr_byx[output_c + 1] = requantize(acc1, output_c + 1, output_multipliers, output_shifts, p);
            weight_idx_o += 2 * filter_oc_size;
          }

          // One output channel remains when this group has an odd number of outputs.
          for (; output_c < output_c_end; ++output_c) {
            // The start addresses for this output channel's valid filter rows.
            const int8_t *weight_addr_oy = weight_idx_o + weight_idx_y;
            int64_t input_idx_by_tap = input_idx_by;
            int32_t acc = 0;

            for (int filter_y = filter_y_start; filter_y < filter_y_end;
                 ++filter_y, input_idx_by_tap += input_y_step, weight_addr_oy += filter_y_size) {
              const int8_t *input_addr_by = input + input_idx_by_tap;
              const int8_t *weight_addr_oyx = weight_addr_oy + weight_idx_x;
              int64_t input_idx_xg_tap = input_idx_xg;

              for (int filter_x = filter_x_start; filter_x < filter_x_end; 
                   ++filter_x, input_idx_xg_tap += input_x_step, weight_addr_oyx += p->filter_input_C) {

                // Prepare start addresses for this tap and walk the group's input channels.
                const int8_t *input_addr = input_addr_by + input_idx_xg_tap;
                const int8_t *input_byxc_end = input_addr + p->filter_input_C;
                const int8_t *weight_addr = weight_addr_oyx;

                /* 1x1 inner loop
                   Resource usage per iteration (MAC loop only):
                      Input addr                 1
                      Weight addrs               1
                      Loop termination           1
                      Input offset               1
                      Adjusted input             1
                      Weight / product temps     1
                      Accumulators               1
                      Total                      7
                */
                while (input_addr != input_byxc_end) {
                  int32_t input_q = (int32_t)*input_addr + p->input_offset;
                  acc += (int32_t)*weight_addr * input_q;
                  ++input_addr;
                  ++weight_addr;
                }
              }
            }

            if (bias != 0) acc += bias[output_c];
            output_addr_byx[output_c] = requantize(acc, output_c, output_multipliers, output_shifts, p);
            weight_idx_o += filter_oc_size;
          }
        }
        output_addr_byx += p->output_C;
      }
    }
  }
}


/*
 * Layout:
 *   input  = NHWC: [batch, input_y, input_x, input_channel]
 *   filter = OHWI: [output_channel, filter_y, filter_x, input_channel]
 *   output = NHWC: [batch, output_y, output_x, output_channel]
 *
 * Math for one output element:
 *   acc = sum(filter_q * (input_q - input_zp)) + bias_q[output_c]
 *   output_multiplier[output_c] = input_scale * filter_scale[output_c] / output_scale
 *   output_q = clamp(round(acc * output_multiplier[output_c]) + output_zero_point,
 *                    activation_min, activation_max)
 *
 * Notes:
 *   1. INT8 filters are symmetric, so filter_zero_point = 0.
 *   2. bias_q is divided by input_scale * filter_scale[output_c],
 *      it can therefore be added before output scaling.
 *   3. multiplier/shift are per output channel because filter_scale is
 *      per output channel.
 */
#if defined(CVW_B3_XCLIP8)
void conv2d_s8_xclip8(const int8_t *input,
#else
void conv2d_s8(const int8_t *input,
#endif
               const int8_t *filter,
               const int32_t *bias,
               const int32_t *output_multipliers,
               const int32_t *output_shifts,
               int8_t *output,
               const Conv2DParams *p) {

  const int use_fast_path = p->filter_H == 1
                        && p->filter_W == 1
                        && p->input_C == p->filter_input_C
                        && p->pad_H == 0
                        && p->pad_W == 0
                        && p->input_offset == 0
                        && ((p->input_C >> 3) << 3) == p->input_C
                        && ((p->output_C >> 2) << 2) == p->output_C
                        && (((uintptr_t)input & 7u) == 0)
                        && (((uintptr_t)filter & 7u) == 0);

  if (use_fast_path) {
    conv_fast_s8(input, filter, bias, output_multipliers, output_shifts, output, p);
    return;
  }

  conv_s8(input, filter, bias, output_multipliers, output_shifts, output, p);
}
