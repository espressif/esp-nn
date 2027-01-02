// Copyright 2020-2021 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <esp_nn_defs.h>
#include <esp_nn_ansi_headers.h>

#include <common_functions.h>
#include "esp_nn_scratch_ptr.h"

/* 1x1 convolution, four pixels and four output channels at a time, in
 * esp_nn_conv_s8_1x1_4px. It interleaves four input pixels in the scratch
 * buffer. Without a buffer the 1x1 path below runs, with the same output. The
 * ESP32-P4 and ESP32-S31 have their own 1x1 kernels.
 * The size does not depend on __riscv, so that a Linux build of this file for
 * one of these chips reports what the device needs. */
#if !defined(SKIP_NUDGE) && !defined(CONFIG_NN_SKIP_NUDGE) && !defined(__XTENSA__) && \
        !defined(CONFIG_IDF_TARGET_ESP32) && !defined(CONFIG_IDF_TARGET_ESP32S2) && \
        !defined(CONFIG_IDF_TARGET_ESP32S3) && !defined(CONFIG_IDF_TARGET_ESP32P4) && \
        !defined(CONFIG_IDF_TARGET_ESP32S31)
#define CONV_1X1_4PX 1
#define CONV_1X1_4PX_MAX_IN_CH 256
#define CONV_1X1_4PX_MIN_OUT_CH 8       /* packing the input costs more than it saves below this */
ESP_NN_SCRATCH_PTR(int16_t *, conv_1x1_pack);
#endif

int esp_nn_get_conv_scratch_size_opt(const data_dims_t *input_dims,
                                     const data_dims_t *filter_dims,
                                     const data_dims_t *output_dims,
                                     const conv_params_t *conv_params)
{
#if CONV_1X1_4PX
    const int32_t in_channels = input_dims->channels;
    const int32_t out_channels = output_dims->channels;
    if (filter_dims->width == 1 && filter_dims->height == 1 &&
        in_channels == filter_dims->channels &&
        in_channels >= 4 && in_channels <= CONV_1X1_4PX_MAX_IN_CH && in_channels % 4 == 0 &&
        out_channels >= CONV_1X1_4PX_MIN_OUT_CH && out_channels % 4 == 0 &&
        output_dims->width * output_dims->height >= 4 &&
        conv_params->padding.width == 0 && conv_params->padding.height == 0) {
        return 4 * in_channels * (int) sizeof(int16_t);
    }
#endif
    return 0;
}

void esp_nn_set_conv_scratch_buf_opt(const void *buf)
{
#if CONV_1X1_4PX
    ESP_NN_SCRATCH_SET(conv_1x1_pack, (int16_t *) buf);
#endif
}

#if defined(__riscv)
/*
 * Four output channels at a time: each input value is loaded and offset once
 * for four filters. This needs more registers than Xtensa's window has, so
 * only RISC-V takes it.
 */
#define CONV_OPT_4_OUT_CH 1

/* Adds the products of one contiguous run of `len` input values with the
 * filters of four output channels, which are `filter_size` bytes apart. */
__NN_FORCE_INLINE__ void esp_nn_conv_acc_4ch(const int8_t *input_ptr,
                                             const int8_t *filter_ptr0,
                                             const int32_t filter_size,
                                             const int32_t len,
                                             const int32_t input_offset,
                                             int32_t acc[4])
{
    const int8_t *filter_ptr1 = filter_ptr0 + filter_size;
    const int8_t *filter_ptr2 = filter_ptr1 + filter_size;
    const int8_t *filter_ptr3 = filter_ptr2 + filter_size;
    int32_t acc0 = acc[0], acc1 = acc[1], acc2 = acc[2], acc3 = acc[3];

    int32_t idx = 0;
    for (; idx < len - 1; idx += 2) {
        const int32_t in0 = input_ptr[0] + input_offset;
        const int32_t in1 = input_ptr[1] + input_offset;
        input_ptr += 2;
        acc0 += in0 * filter_ptr0[0];
        acc1 += in0 * filter_ptr1[0];
        acc2 += in0 * filter_ptr2[0];
        acc3 += in0 * filter_ptr3[0];
        acc0 += in1 * filter_ptr0[1];
        acc1 += in1 * filter_ptr1[1];
        acc2 += in1 * filter_ptr2[1];
        acc3 += in1 * filter_ptr3[1];
        filter_ptr0 += 2;
        filter_ptr1 += 2;
        filter_ptr2 += 2;
        filter_ptr3 += 2;
    }
    if (idx < len) {
        const int32_t in0 = *input_ptr + input_offset;
        acc0 += in0 * *filter_ptr0;
        acc1 += in0 * *filter_ptr1;
        acc2 += in0 * *filter_ptr2;
        acc3 += in0 * *filter_ptr3;
    }
    acc[0] = acc0;
    acc[1] = acc1;
    acc[2] = acc2;
    acc[3] = acc3;
}

/* Bias, requantize, clamp and store four output channels. Not inlined: both
 * callers share it, which saves flash for one call per four outputs. */
__attribute__ ((noinline))
static void esp_nn_conv_store_4ch(const int32_t acc[4],
                                  const int32_t *bias,
                                  const int32_t *out_mult,
                                  const int32_t *out_shift,
                                  const int32_t out_offset,
                                  const int32_t activation_min,
                                  const int32_t activation_max,
                                  int8_t *out_data)
{
    for (int i = 0; i < 4; i++) {
        int32_t conv_out = acc[i];
        if (bias) {
            conv_out += bias[i];
        }
        conv_out = esp_nn_requantize(conv_out, out_mult[i], out_shift[i]);
        conv_out += out_offset;
        conv_out = max(conv_out, activation_min);
        conv_out = min(conv_out, activation_max);
        out_data[i] = (int8_t) conv_out;
    }
}

/* Remaining one, two or three output channels after the groups of four. One
 * contiguous run of `len` input values against one filter. */
static inline int32_t esp_nn_conv_dot_1ch(const int8_t *input_ptr, const int8_t *filter_ptr,
                                          const int32_t len, const int32_t input_offset)
{
    int32_t conv_out = 0;
    int32_t idx = 0;
    for (; idx < len - 3; idx += 4) {
        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
    }
    for (; idx < len; idx++) {
        conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
    }
    return conv_out;
}

static inline int8_t esp_nn_conv_finish_1ch(int32_t conv_out, const int32_t *bias, const int32_t ch,
                                            const conv_params_t *conv_params,
                                            const quant_data_t *quant_data)
{
    if (bias) {
        conv_out += bias[ch];
    }
    conv_out = esp_nn_requantize(conv_out, quant_data->mult[ch], quant_data->shift[ch]);
    conv_out += conv_params->out_offset;
    conv_out = max(conv_out, conv_params->activation.min);
    conv_out = min(conv_out, conv_params->activation.max);
    return (int8_t) conv_out;
}

/*
 * The two kernels below walk the output in channel groups: they fix four
 * output channels, compute them for every output pixel, then move to the next
 * four. The four filters stay in the cache while the whole output is computed,
 * so weights kept in flash are read from flash once. Looping over pixels first
 * and all filters inside rereads every filter at every pixel, which is slower
 * than one channel at a time once the weights are larger than the cache. The
 * sums are formed in the same order as before, so the output is bit-exact.
 *
 * esp_nn_conv_s8_opt takes the reference loop instead where the groups have
 * nothing to gain: fewer than four output channels, a single output pixel with
 * filters larger than the cache (reading four filters side by side from flash
 * was slower there), and a single 1x1 output pixel with few input channels
 * (the group setup costs more than the shared loads save).
 */
#define CONV_CACHE_BYTES (16 * 1024)
#define CONV_1X1_MIN_IN_CH 32      /* for a single output pixel */

#if CONV_1X1_4PX
/* acc[j][i] = sum over k of in[4 * k + i] * filter[j * len + k]: four pixels
 * (i) by four output channels (j). Every input and every weight is loaded
 * once for four products. len is a multiple of 4. */
__NN_FORCE_INLINE__ void esp_nn_conv_1x1_acc_4x4(const int16_t *in, const int8_t *filter,
                                                 const int32_t len, int32_t acc[4][4])
{
#if defined(__riscv_mul) && defined(__OPTIMIZE__) && !defined(__clang__)
    /* 16 accumulators, 5 pointers, 4 inputs, a weight and a product: 27
     * registers, all that is left with a frame pointer. The end pointer stays
     * on the stack, and ra is a scratch register here. */
    const int8_t *filter1 = filter + len;
    const int8_t *filter2 = filter1 + len;
    const int8_t *filter3 = filter2 + len;
    const int16_t *end = in + 4 * len;
    __asm__ volatile (
        "li %0,0\n"
        "li %1,0\n"
        "li %2,0\n"
        "li %3,0\n"
        "li %4,0\n"
        "li %5,0\n"
        "li %6,0\n"
        "li %7,0\n"
        "li %8,0\n"
        "li %9,0\n"
        "li %10,0\n"
        "li %11,0\n"
        "li %12,0\n"
        "li %13,0\n"
        "li %14,0\n"
        "li %15,0\n"
        "1:\n"
        ".irp off,0,8,0,8\n"
        "lb t4,0(%17)\n"
        "lh t0,\\off+0(%16)\n"
        "lh t1,\\off+2(%16)\n"
        "lh t2,\\off+4(%16)\n"
        "lh t3,\\off+6(%16)\n"
        "addi %17,%17,1\n"
        "mul ra,t0,t4\n"
        "add %0,%0,ra\n"
        "mul ra,t1,t4\n"
        "add %1,%1,ra\n"
        "mul ra,t2,t4\n"
        "add %2,%2,ra\n"
        "mul ra,t3,t4\n"
        "add %3,%3,ra\n"
        "lb t4,0(%18)\n"
        "addi %18,%18,1\n"
        "mul ra,t0,t4\n"
        "add %4,%4,ra\n"
        "mul ra,t1,t4\n"
        "add %5,%5,ra\n"
        "mul ra,t2,t4\n"
        "add %6,%6,ra\n"
        "mul ra,t3,t4\n"
        "add %7,%7,ra\n"
        "lb t4,0(%19)\n"
        "addi %19,%19,1\n"
        "mul ra,t0,t4\n"
        "add %8,%8,ra\n"
        "mul ra,t1,t4\n"
        "add %9,%9,ra\n"
        "mul ra,t2,t4\n"
        "add %10,%10,ra\n"
        "mul ra,t3,t4\n"
        "add %11,%11,ra\n"
        "lb t4,0(%20)\n"
        "addi %20,%20,1\n"
        "mul ra,t0,t4\n"
        "add %12,%12,ra\n"
        "mul ra,t1,t4\n"
        "add %13,%13,ra\n"
        "mul ra,t2,t4\n"
        "add %14,%14,ra\n"
        "mul ra,t3,t4\n"
        "add %15,%15,ra\n"
        ".if \\off\n"
        "addi %16,%16,16\n"
        ".endif\n"
        ".endr\n"
        "lw ra,%21\n"
        "bne %16,ra,1b\n"
        : "=&r"(acc[0][0]), "=&r"(acc[0][1]), "=&r"(acc[0][2]), "=&r"(acc[0][3]),
          "=&r"(acc[1][0]), "=&r"(acc[1][1]), "=&r"(acc[1][2]), "=&r"(acc[1][3]),
          "=&r"(acc[2][0]), "=&r"(acc[2][1]), "=&r"(acc[2][2]), "=&r"(acc[2][3]),
          "=&r"(acc[3][0]), "=&r"(acc[3][1]), "=&r"(acc[3][2]), "=&r"(acc[3][3]),
          "+&r"(in), "+&r"(filter), "+&r"(filter1), "+&r"(filter2), "+&r"(filter3)
        : "m"(end)
        : "memory", "t0", "t1", "t2", "t3", "t4", "ra");
#else
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            acc[j][i] = 0;
        }
    }
    for (int32_t k = 0; k < len; k++) {
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 4; i++) {
                acc[j][i] += in[4 * k + i] * filter[j * len + k];
            }
        }
    }
#endif
}

/* esp_nn_requantize() for a right shift of 1 to 29 and |val| < 2^27, with both
 * roundings in one shift. high = floor(val * mult / 2^30) fits in 28 bits. The
 * doubling high multiply rounds to (high + 1) >> 1, and the rounding division
 * by 2^shift of that is (high + 1 + 2^shift - 2 * (high < 0)) >> (shift + 1). */
__NN_FORCE_INLINE__ int32_t esp_nn_requantize_1shift(int32_t val, int32_t mult, int32_t shift)
{
    const int32_t high = (int32_t) (((int64_t) (val * 4) * mult) >> 32);
    return (high + (1 + (1 << shift)) - 2 * (high < 0)) >> (shift + 1);
}

/* Bias, requantize, clamp and store four pixels of four output channels. */
__attribute__ ((noinline))
static void esp_nn_conv_1x1_store_4x4(int32_t acc[4][4], int8_t *out_data,
                                      const int32_t out_channels, const int32_t *bias,
                                      const quant_data_t *quant_data, const int32_t ch,
                                      const conv_params_t *conv_params)
{
    const int32_t out_offset = conv_params->out_offset;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;
    for (int j = 0; j < 4; j++) {
        const int32_t mult = quant_data->mult[ch + j];
        const int32_t shift = -quant_data->shift[ch + j];
        const int32_t ch_bias = bias ? bias[ch + j] : 0;
        if (shift >= 1 && shift <= 29 && ch_bias >= -(1 << 26) && ch_bias <= (1 << 26)) {
            /* 255 * 128 * CONV_1X1_4PX_MAX_IN_CH + 2^26 < 2^27 */
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                int32_t out = esp_nn_requantize_1shift(acc[j][i] + ch_bias, mult, shift);
                out += out_offset;
                out = max(out, activation_min);
                out = min(out, activation_max);
                out_data[i * out_channels + j] = (int8_t) out;
            }
        } else {
            for (int i = 0; i < 4; i++) {
                out_data[i * out_channels + j] = esp_nn_conv_finish_1ch(acc[j][i], bias, ch + j,
                                                                       conv_params, quant_data);
            }
        }
    }
}

__attribute__ ((noinline))
static void esp_nn_conv_s8_1x1_4px(const data_dims_t *input_dims,
                                   const int8_t *input_data,
                                   const int8_t *filter_data,
                                   const int32_t *bias,
                                   const data_dims_t *output_dims,
                                   int8_t *out_data,
                                   const conv_params_t *conv_params,
                                   const quant_data_t *quant_data,
                                   int16_t *pack)
{
    const int32_t in_channels = input_dims->channels;
    const int32_t out_channels = output_dims->channels;
    const int32_t out_wd = output_dims->width;
    const int32_t out_pixels = out_wd * output_dims->height;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t x_step = conv_params->stride.width * in_channels;
    const int32_t y_step = conv_params->stride.height * input_dims->width * in_channels;
    /* Output channels whose filters fill half of the cache. The other half is
     * for the code and the input. They are computed for all pixels before the
     * next ones, so weights in flash are read from flash once. */
    const int32_t tile = max(4, CONV_CACHE_BYTES / (8 * in_channels) * 4);

    for (int32_t first = 0; first < out_channels; first += tile) {
        const int32_t last = min(out_channels, first + tile);
        int32_t pixel = 0;
        for (; pixel <= out_pixels - 4; pixel += 4) {
            const int8_t *in[4];
            for (int i = 0; i < 4; i++) {
                const int32_t out_y = (pixel + i) / out_wd;
                const int32_t out_x = (pixel + i) - out_y * out_wd;
                in[i] = input_data + out_y * y_step + out_x * x_step;
            }
            for (int32_t k = 0; k < in_channels; k++) {
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    pack[4 * k + i] = in[i][k] + input_offset;
                }
            }
            for (int32_t ch = first; ch < last; ch += 4) {
                int32_t acc[4][4];
                esp_nn_conv_1x1_acc_4x4(pack, filter_data + ch * in_channels, in_channels, acc);
                esp_nn_conv_1x1_store_4x4(acc, out_data + pixel * out_channels + ch, out_channels,
                                          bias, quant_data, ch, conv_params);
            }
        }
        for (; pixel < out_pixels; pixel++) {
            const int32_t out_y = pixel / out_wd;
            const int32_t out_x = pixel - out_y * out_wd;
            const int8_t *input_ptr = input_data + out_y * y_step + out_x * x_step;
            for (int32_t ch = first; ch < last; ch += 4) {
                int32_t acc[4] = {0, 0, 0, 0};
                esp_nn_conv_acc_4ch(input_ptr, filter_data + ch * in_channels, in_channels,
                                    in_channels, input_offset, acc);
                esp_nn_conv_store_4ch(acc, bias ? bias + ch : NULL, quant_data->mult + ch,
                                      quant_data->shift + ch, conv_params->out_offset,
                                      conv_params->activation.min, conv_params->activation.max,
                                      out_data + pixel * out_channels + ch);
            }
        }
    }
}
#endif /* CONV_1X1_4PX */

__attribute__ ((noinline))
static void esp_nn_conv_s8_1x1_by_channel(const data_dims_t *input_dims,
                                          const int8_t *input_data,
                                          const int8_t *filter_data,
                                          const int32_t *bias,
                                          const data_dims_t *output_dims,
                                          int8_t *out_data,
                                          const conv_params_t *conv_params,
                                          const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    int32_t ch = 0;

    for (; ch < out_channels - 3; ch += 4) {
        const int8_t *filter_ptr = filter_data + ch * in_channels;
        int8_t *out_ptr = out_data + ch;
        for (int32_t out_y = 0; out_y < out_ht; out_y++) {
            const int8_t *input_row = input_data + out_y * stride_ht * input_wd * in_channels;
            for (int32_t out_x = 0; out_x < out_wd; out_x++) {
                int32_t acc[4] = {0, 0, 0, 0};
                esp_nn_conv_acc_4ch(input_row + out_x * stride_wd * in_channels, filter_ptr,
                                    in_channels, in_channels, input_offset, acc);
                esp_nn_conv_store_4ch(acc, bias ? bias + ch : NULL, quant_data->mult + ch,
                                      quant_data->shift + ch, conv_params->out_offset,
                                      conv_params->activation.min,
                                      conv_params->activation.max, out_ptr);
                out_ptr += out_channels;
            }
        }
    }
    for (; ch < out_channels; ch++) {
        const int8_t *filter_ptr = filter_data + ch * in_channels;
        int8_t *out_ptr = out_data + ch;
        for (int32_t out_y = 0; out_y < out_ht; out_y++) {
            const int8_t *input_row = input_data + out_y * stride_ht * input_wd * in_channels;
            for (int32_t out_x = 0; out_x < out_wd; out_x++) {
                const int32_t conv_out = esp_nn_conv_dot_1ch(input_row + out_x * stride_wd * in_channels,
                                                             filter_ptr, in_channels, input_offset);
                *out_ptr = esp_nn_conv_finish_1ch(conv_out, bias, ch, conv_params, quant_data);
                out_ptr += out_channels;
            }
        }
    }
}

__attribute__ ((noinline))
static void esp_nn_conv_s8_by_channel(const data_dims_t *input_dims,
                                      const int8_t *input_data,
                                      const data_dims_t *filter_dims,
                                      const int8_t *filter_data,
                                      const int32_t *bias,
                                      const data_dims_t *output_dims,
                                      int8_t *out_data,
                                      const conv_params_t *conv_params,
                                      const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;
    const int32_t filter_size = in_channels * filter_ht * filter_wd;
    int32_t ch = 0;

    for (; ch < out_channels - 3; ch += 4) {
        const int8_t *filter_group = filter_data + ch * filter_size;
        int8_t *out_ptr = out_data + ch;
        for (int32_t out_y = 0; out_y < out_ht; out_y++) {
            const int32_t base_y = stride_ht * out_y - pad_ht;
            const int32_t y_start = max(0, -base_y);
            const int32_t y_end = min(filter_ht, input_ht - base_y);
            for (int32_t out_x = 0; out_x < out_wd; out_x++) {
                const int32_t base_x = stride_wd * out_x - pad_wd;
                const int32_t x_start = max(0, -base_x);
                const int32_t x_end = min(filter_wd, input_wd - base_x);
                /* The window's part of an input row is one contiguous run. */
                const int32_t run_len = (x_end - x_start) * in_channels;
                int32_t acc[4] = {0, 0, 0, 0};
                for (int32_t filter_y = y_start; filter_y < y_end; filter_y++) {
                    const int8_t *input_ptr = input_data +
                                    ((base_y + filter_y) * input_wd + base_x + x_start) * in_channels;
                    const int8_t *filter_ptr = filter_group +
                                    (filter_y * filter_wd + x_start) * in_channels;
                    esp_nn_conv_acc_4ch(input_ptr, filter_ptr, filter_size, run_len,
                                        input_offset, acc);
                }
                esp_nn_conv_store_4ch(acc, bias ? bias + ch : NULL, quant_data->mult + ch,
                                      quant_data->shift + ch, conv_params->out_offset,
                                      conv_params->activation.min,
                                      conv_params->activation.max, out_ptr);
                out_ptr += out_channels;
            }
        }
    }
    for (; ch < out_channels; ch++) {
        const int8_t *filter_ch = filter_data + ch * filter_size;
        int8_t *out_ptr = out_data + ch;
        for (int32_t out_y = 0; out_y < out_ht; out_y++) {
            const int32_t base_y = stride_ht * out_y - pad_ht;
            const int32_t y_start = max(0, -base_y);
            const int32_t y_end = min(filter_ht, input_ht - base_y);
            for (int32_t out_x = 0; out_x < out_wd; out_x++) {
                const int32_t base_x = stride_wd * out_x - pad_wd;
                const int32_t x_start = max(0, -base_x);
                const int32_t x_end = min(filter_wd, input_wd - base_x);
                int32_t conv_out = 0;
                for (int32_t filter_y = y_start; filter_y < y_end; filter_y++) {
                    for (int32_t filter_x = x_start; filter_x < x_end; filter_x++) {
                        conv_out += esp_nn_conv_dot_1ch(input_data +
                                        ((base_y + filter_y) * input_wd + base_x + filter_x) * in_channels,
                                        filter_ch + (filter_y * filter_wd + filter_x) * in_channels,
                                        in_channels, input_offset);
                    }
                }
                *out_ptr = esp_nn_conv_finish_1ch(conv_out, bias, ch, conv_params, quant_data);
                out_ptr += out_channels;
            }
        }
    }
}
#endif

__attribute__ ((noinline))
static void esp_nn_conv_s8_1x1(const data_dims_t *input_dims,
                               const int8_t *input_data,
                               const int8_t *filter_data,
                               const int32_t *bias,
                               const data_dims_t *output_dims,
                               int8_t *out_data,
                               const conv_params_t *conv_params,
                               const quant_data_t *quant_data)
{
    const uint16_t input_wd = input_dims->width;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    for (int32_t in_row = 0; in_row < out_ht * stride_ht; in_row += stride_ht) {
        for (int32_t in_col = 0; in_col < out_wd * stride_wd; in_col += stride_wd) {
            const int32_t *out_mult = quant_data->mult;
            const int32_t *out_shift = quant_data->shift;
            const int8_t *filter_ptr = filter_data;
            const int8_t *input_base_ptr = input_data + (in_row * input_wd + in_col) * in_channels;
            int32_t out_ch_idx = 0;
            for (; out_ch_idx < out_channels; out_ch_idx++) {
                int32_t conv_out = 0;

                const int8_t *input_ptr = input_base_ptr;

                int32_t in_ch_idx = 0;
                for (; in_ch_idx < in_channels - 3; in_ch_idx += 4) {
                    conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                    conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                    conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                    conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                }
                for (; in_ch_idx < in_channels; in_ch_idx ++) {
                    conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                }
                if (bias) {
                    conv_out += bias[out_ch_idx];
                }
                conv_out = esp_nn_requantize(conv_out, *out_mult++, *out_shift++);
                conv_out += out_offset;
                conv_out = max(conv_out, activation_min);
                conv_out = min(conv_out, activation_max);
                *out_data++ = (int8_t) conv_out;
            }
        }
    }
}

/**
 * Assumption 1: i/p channels == o/p channels
 * Assumption 2: Pointers are valid
 * Assumption 3: dialation width = 1
 */
void esp_nn_conv_s8_opt(const data_dims_t *input_dims,
                        const int8_t *input_data,
                        const data_dims_t *filter_dims,
                        const int8_t *filter_data,
                        const int32_t *bias,
                        const data_dims_t *output_dims,
                        int8_t *out_data,
                        const conv_params_t *conv_params,
                        const quant_data_t *quant_data)
{
    const uint16_t filter_wd = filter_dims->width;
    const uint16_t filter_ht = filter_dims->height;

    /* Grouped conv (filter_ch < input_ch) must be caught BEFORE the 1x1
     * fast path: a grouped 1x1 would otherwise run at full input depth and
     * produce wrong results. The S3/PIE dispatches already catch this. */
    if (input_dims->channels != filter_dims->channels) {
        esp_nn_conv_s8_ansi(input_dims, input_data, filter_dims, filter_data,
                            bias, output_dims, out_data, conv_params, quant_data);
        return;
    }

#if CONV_OPT_4_OUT_CH
    {
        const int32_t filter_size = input_dims->channels * filter_wd * filter_ht;
        const int32_t out_pixels = output_dims->width * output_dims->height;

        const bool one_pixel_gains = filter_size * output_dims->channels <= CONV_CACHE_BYTES &&
                                     (filter_wd * filter_ht > 1 || filter_size >= CONV_1X1_MIN_IN_CH);

        /* Everything else falls through to the reference loop below. */
        if (output_dims->channels >= 4 && (out_pixels > 1 || one_pixel_gains)) {
            /* The 1x1 path does not handle padding. Padded 1x1 takes the general path. */
            if (filter_wd == 1 && filter_ht == 1 &&
                conv_params->padding.width == 0 && conv_params->padding.height == 0) {
#if CONV_1X1_4PX
                int16_t *pack = ESP_NN_SCRATCH_GET(conv_1x1_pack);
                if (pack && ((uintptr_t) pack & 1) == 0 &&
                    conv_params->in_offset >= -127 && conv_params->in_offset <= 128 &&
                    esp_nn_get_conv_scratch_size_opt(input_dims, filter_dims, output_dims,
                                                     conv_params) > 0) {
                    esp_nn_conv_s8_1x1_4px(input_dims, input_data, filter_data, bias, output_dims,
                                           out_data, conv_params, quant_data, pack);
                    return;
                }
#endif
                esp_nn_conv_s8_1x1_by_channel(input_dims, input_data, filter_data, bias,
                                              output_dims, out_data, conv_params, quant_data);
            } else {
                esp_nn_conv_s8_by_channel(input_dims, input_data, filter_dims, filter_data, bias,
                                          output_dims, out_data, conv_params, quant_data);
            }
            return;
        }
    }
#endif

    /* The 1x1 path does not handle padding. Padded 1x1 takes the general path. */
    if (filter_wd == 1 && filter_ht == 1 &&
        conv_params->padding.width == 0 && conv_params->padding.height == 0) {
        esp_nn_conv_s8_1x1(input_dims, input_data, filter_data, bias,
                           output_dims, out_data, conv_params, quant_data);
        return;
    }

    const uint16_t input_wd = input_dims->width;
    const uint16_t input_ht = input_dims->height;
    const uint16_t in_channels = input_dims->channels;
    const int32_t input_offset = conv_params->in_offset;
    const int32_t out_offset = conv_params->out_offset;
    const uint16_t pad_wd = conv_params->padding.width;
    const uint16_t pad_ht = conv_params->padding.height;
    const uint16_t stride_wd = conv_params->stride.width;
    const uint16_t stride_ht = conv_params->stride.height;
    const uint16_t out_wd = output_dims->width;
    const uint16_t out_ht = output_dims->height;
    const uint16_t out_channels = output_dims->channels;
    const int32_t activation_min = conv_params->activation.min;
    const int32_t activation_max = conv_params->activation.max;

    /* Grouped conv (filter_ch < input_ch): fall back to ansi which handles it */
    if (in_channels != filter_dims->channels) {
        esp_nn_conv_s8_ansi(input_dims, input_data, filter_dims, filter_data,
                            bias, output_dims, out_data, conv_params, quant_data);
        return;
    }

    int32_t out_ch_idx, out_y, out_x, filter_y_idx, filter_x_idx;

    for (out_y = 0; out_y < out_ht; out_y++) {
        for (out_x = 0; out_x < out_wd; out_x++) {
            const int32_t *out_shift = quant_data->shift;
            const int32_t *out_mult = quant_data->mult;
            for (out_ch_idx = 0; out_ch_idx < out_channels; out_ch_idx++) {
                int32_t conv_out = 0;

                const int32_t base_y = stride_ht * out_y - pad_ht;
                const int32_t base_x = stride_wd * out_x - pad_wd;

                const int32_t filter_y_start = max(0, -base_y);
                const int32_t filter_x_start = max(0, -base_x);

                const int32_t filter_y_end = min(filter_ht, input_ht - base_y);
                const int32_t filter_x_end = min(filter_wd, input_wd - base_x);

                for (filter_y_idx = filter_y_start; filter_y_idx < filter_y_end; filter_y_idx++) {
                    for (filter_x_idx = filter_x_start; filter_x_idx < filter_x_end; filter_x_idx++) {
                        const int32_t in_row = base_y + filter_y_idx;
                        const int32_t in_col = base_x + filter_x_idx;

                        const int8_t *input_ptr = input_data +
                                        (in_row * input_wd + in_col) * in_channels;
                        const int8_t *filter_ptr = filter_data +
                                        out_ch_idx * in_channels * filter_ht * filter_wd +
                                        (filter_y_idx * filter_wd + filter_x_idx) * in_channels;
                        int32_t in_ch_idx = 0;
                        for (; in_ch_idx < in_channels - 3; in_ch_idx += 4) {
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        }
                        for (; in_ch_idx < in_channels; in_ch_idx ++) {
                            conv_out += (*input_ptr++ + input_offset) * *filter_ptr++;
                        }
                    }
                }
                if (bias) {
                    conv_out += bias[out_ch_idx];
                }
                conv_out = esp_nn_requantize(conv_out, *out_mult++, *out_shift++);
                conv_out += out_offset;
                conv_out = max(conv_out, activation_min);
                conv_out = min(conv_out, activation_max);
                *out_data++ = (int8_t) conv_out;
            }
        }
    }
}
