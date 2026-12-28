#ifndef XCLIP8_KERNELS_H_
#define XCLIP8_KERNELS_H_

#include <stdint.h>

#include "ca_kernels.h"

/* Full-range Conv2D and DepthwiseConv2D entry points using Xclip8. */
void conv2d_s8_xclip8(const int8_t *input,
                      const int8_t *filter,
                      const int32_t *bias,
                      const int32_t *output_multipliers,
                      const int32_t *output_shifts,
                      int8_t *output,
                      const Conv2DParams *params);

void depthwise_conv2d_s8_xclip8(
    const int8_t *input,
    const int8_t *filter,
    const int32_t *bias,
    const int32_t *output_multipliers,
    const int32_t *output_shifts,
    int8_t *output,
    const DepthwiseConv2DParams *params);

#endif
