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

#include <esp_nn_defs.h>
#include <esp_nn_ansi_headers.h>

#include <common_functions.h>

int esp_nn_get_conv_scratch_size_opt(const data_dims_t *input_dims,
                                     const data_dims_t *filter_dims,
                                     const data_dims_t *output_dims,
                                     const conv_params_t *conv_params)
{
    return 0;
}

void esp_nn_set_conv_scratch_buf_opt(const void *buf)
{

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
