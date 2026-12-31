/*
 * SPDX-FileCopyrightText: 2024-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file        Header definitions to include for esp_nn optimized functions for
 *              the ESP32-P4 platform
 */

#pragma once

#include <stddef.h>

#include "esp_nn_defs.h"
#include "esp_nn_ansi_headers.h"
#if defined(CONFIG_IDF_TARGET_ESP32P4)
#include "esp_nn_fully_connected_mt.h"
#endif

/**
 * @brief       2d - convolution channelwise
 *
 * @note        operation: result += (input + offset) * filter
 *
 *              inputs type: int8_t, output: int8_t
 *              input offsets: although int32_t, they are contained in 8 bits [-128, 127]
 */
void esp_nn_conv_s8_riscv_pie(const data_dims_t *input_dims,
                            const int8_t *input_data,
                            const data_dims_t *filter_dims,
                            const int8_t *filter_data,
                            const int32_t *bias,
                            const data_dims_t *output_dims,
                            int8_t *output_data,
                            const conv_params_t *conv_params,
                            const quant_data_t *quant_data);

int esp_nn_get_conv_scratch_size_riscv_pie(const data_dims_t *input_dims,
                                         const data_dims_t *filter_dims,
                                         const data_dims_t *output_dims,
                                         const conv_params_t *conv_params);
void esp_nn_set_conv_scratch_buf_riscv_pie(const void *buf);

/********************** function defines ***************************/



void esp_nn_mul_broadcast_channel_s8_riscv_pie(const int8_t *input1,
                                               const int8_t *input2_per_ch,
                                               const int32_t input1_offset,
                                               const int32_t input2_offset,
                                               int8_t *output,
                                               const int32_t output_offset,
                                               const int32_t output_mult,
                                               const int32_t output_shift,
                                               const int32_t activation_min,
                                               const int32_t activation_max,
                                               const int32_t total_spatial,
                                               const int32_t channels);

#define esp_nn_mul_broadcast_channel_s8 esp_nn_mul_broadcast_channel_s8_riscv_pie

void esp_nn_add_elementwise_s8_riscv_pie(const int8_t *input1_data,
                                        const int8_t *input2_data,
                                        const int32_t input1_offset,
                                        const int32_t input2_offset,
                                        const int32_t input1_mult,
                                        const int32_t input2_mult,
                                        const int32_t input1_shift,
                                        const int32_t input2_shift,
                                        const int32_t left_shift,
                                        int8_t *output,
                                        const int32_t out_offset,
                                        const int32_t out_mult,
                                        const int32_t out_shift,
                                        const int32_t activation_min,
                                        const int32_t activation_max,
                                        const int32_t size);
void esp_nn_add_elementwise_s8_mt_riscv_pie(const int8_t *input1_data,
                                            const int8_t *input2_data,
                                            const int32_t input1_offset,
                                            const int32_t input2_offset,
                                            const int32_t input1_mult,
                                            const int32_t input2_mult,
                                            const int32_t input1_shift,
                                            const int32_t input2_shift,
                                            const int32_t left_shift,
                                            int8_t *output,
                                            const int32_t out_offset,
                                            const int32_t out_mult,
                                            const int32_t out_shift,
                                            const int32_t activation_min,
                                            const int32_t activation_max,
                                            const int32_t size);

/* Below this many elements, handing half of the add to the other core costs
 * more than it saves (ESP32-P4, PIE kernel: break-even near 650 elements). */
#ifndef ESP_NN_ADD_S8_MT_MIN_SIZE
#define ESP_NN_ADD_S8_MT_MIN_SIZE 1024
#endif

/* Small arrays go to the single-core kernel at the call site, without the
 * dual-core front's call and claim. */
static inline __attribute__((always_inline))
void esp_nn_add_elementwise_s8_riscv_pie_gate(const int8_t *input1_data,
                                              const int8_t *input2_data,
                                              const int32_t input1_offset,
                                              const int32_t input2_offset,
                                              const int32_t input1_mult,
                                              const int32_t input2_mult,
                                              const int32_t input1_shift,
                                              const int32_t input2_shift,
                                              const int32_t left_shift,
                                              int8_t *output,
                                              const int32_t out_offset,
                                              const int32_t out_mult,
                                              const int32_t out_shift,
                                              const int32_t activation_min,
                                              const int32_t activation_max,
                                              const int32_t size)
{
    if (size < ESP_NN_ADD_S8_MT_MIN_SIZE) {
        esp_nn_add_elementwise_s8_riscv_pie(input1_data, input2_data, input1_offset,
                                            input2_offset, input1_mult, input2_mult,
                                            input1_shift, input2_shift, left_shift,
                                            output, out_offset, out_mult, out_shift,
                                            activation_min, activation_max, size);
    } else {
        esp_nn_add_elementwise_s8_mt_riscv_pie(input1_data, input2_data, input1_offset,
                                               input2_offset, input1_mult, input2_mult,
                                               input1_shift, input2_shift, left_shift,
                                               output, out_offset, out_mult, out_shift,
                                               activation_min, activation_max, size);
    }
}
#define esp_nn_add_elementwise_s8 esp_nn_add_elementwise_s8_riscv_pie_gate

void esp_nn_mul_elementwise_s8_riscv_pie(const int8_t *input1_data,
                                        const int8_t *input2_data,
                                        const int32_t input1_offset,
                                        const int32_t input2_offset,
                                        int8_t *output,
                                        const int32_t out_offset,
                                        const int32_t out_mult,
                                        const int32_t out_shift,
                                        const int32_t activation_min,
                                        const int32_t activation_max,
                                        const int32_t size);
void esp_nn_mul_elementwise_s8_mt(const int8_t *input1_data,
                                  const int8_t *input2_data,
                                  const int32_t input1_offset,
                                  const int32_t input2_offset,
                                  int8_t *output,
                                  const int32_t out_offset,
                                  const int32_t out_mult,
                                  const int32_t out_shift,
                                  const int32_t activation_min,
                                  const int32_t activation_max,
                                  const int32_t size);
#define esp_nn_mul_elementwise_s8 esp_nn_mul_elementwise_s8_mt

void esp_nn_depthwise_conv_s8_riscv_pie(const data_dims_t *input_dims,
                                       const int8_t *input_data,
                                       const data_dims_t *filter_dims,
                                       const int8_t *filter_data,
                                       const int32_t *bias,
                                       const data_dims_t *output_dims,
                                       int8_t *out_data,
                                       const dw_conv_params_t *conv_params,
                                       const quant_data_t *quant_data);
int esp_nn_get_depthwise_conv_scratch_size_riscv_pie(const data_dims_t *input_dims,
                                                    const data_dims_t *filter_dims,
                                                    const data_dims_t *output_dims,
                                                    const dw_conv_params_t *conv_params);
void esp_nn_set_depthwise_conv_scratch_buf_riscv_pie(const void *buf);
#define esp_nn_depthwise_conv_s8 esp_nn_depthwise_conv_s8_riscv_pie

#define esp_nn_conv_s8 esp_nn_conv_s8_riscv_pie

#define esp_nn_get_conv_scratch_size esp_nn_get_conv_scratch_size_riscv_pie
#define esp_nn_set_conv_scratch_buf esp_nn_set_conv_scratch_buf_riscv_pie

#define esp_nn_get_depthwise_conv_scratch_size esp_nn_get_depthwise_conv_scratch_size_riscv_pie
#define esp_nn_set_depthwise_conv_scratch_buf esp_nn_set_depthwise_conv_scratch_buf_riscv_pie

/* Functions not yet optimized for P4 - use ANSI fallback */
void esp_nn_hard_swish_s8_riscv_pie(const int8_t *input, int8_t *output,
                                   const int32_t size,
                                   const int16_t input_zero_point,
                                   const int16_t output_mult_fxp,
                                   const int16_t reluish_mult_fxp,
                                   const int32_t reluish_mult_exp,
                                   const int32_t output_mult_exp,
                                   const int16_t output_zero_point);
#define esp_nn_hard_swish_s8 esp_nn_hard_swish_s8_riscv_pie
#define esp_nn_get_hard_swish_scratch_size() 0
#define esp_nn_set_hard_swish_scratch_buf(buf)

void esp_nn_mean_nhwc_s8_riscv_pie(const int8_t *input, int8_t *output,
                                  const int32_t height, const int32_t width,
                                  const int32_t channels,
                                  const int32_t input_zero_point,
                                  const int32_t output_zero_point,
                                  const int32_t multiplier,
                                  const int32_t shift);
#define esp_nn_mean_nhwc_s8 esp_nn_mean_nhwc_s8_riscv_pie

void esp_nn_relu6_s8_riscv_pie(int8_t *data, uint16_t size);
#define esp_nn_relu6_s8 esp_nn_relu6_s8_riscv_pie

void esp_nn_avg_pool_s8_riscv_pie(const int8_t *input,
                                 const uint16_t input_wd,
                                 const uint16_t input_ht,
                                 int8_t *output,
                                 const uint16_t output_wd,
                                 const uint16_t output_ht,
                                 const uint16_t stride_wd,
                                 const uint16_t stride_ht,
                                 const uint16_t filter_wd,
                                 const uint16_t filter_ht,
                                 const uint16_t pad_wd,
                                 const uint16_t pad_ht,
                                 const int32_t activation_min,
                                 const int32_t activation_max,
                                 const uint16_t channels);
#define esp_nn_avg_pool_s8 esp_nn_avg_pool_s8_riscv_pie
void esp_nn_max_pool_s8_riscv_pie(const int8_t *input,
                                 const uint16_t input_wd,
                                 const uint16_t input_ht,
                                 int8_t *output,
                                 const uint16_t output_wd,
                                 const uint16_t output_ht,
                                 const uint16_t stride_wd,
                                 const uint16_t stride_ht,
                                 const uint16_t filter_wd,
                                 const uint16_t filter_ht,
                                 const uint16_t pad_wd,
                                 const uint16_t pad_ht,
                                 const int32_t activation_min,
                                 const int32_t activation_max,
                                 const uint16_t channels);
#define esp_nn_max_pool_s8 esp_nn_max_pool_s8_riscv_pie

void esp_nn_fully_connected_s8_riscv_pie(const int8_t *input_data,
                                        const int32_t input_offset,
                                        const uint16_t row_len,
                                        const int8_t *filter_data,
                                        const int32_t filter_offset,
                                        const int32_t *bias,
                                        int8_t *out_data,
                                        const uint16_t out_channels,
                                        const int32_t out_offset,
                                        const int32_t out_shift,
                                        const int32_t out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max);
void esp_nn_fully_connected_per_ch_s8_riscv_pie(const int8_t *input_data,
                                        const int32_t input_offset,
                                        const uint16_t row_len,
                                        const int8_t *filter_data,
                                        const int32_t filter_offset,
                                        const int32_t *bias,
                                        int8_t *out_data,
                                        const uint16_t out_channels,
                                        const int32_t out_offset,
                                        const int32_t *out_shift,
                                        const int32_t *out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max);
void esp_nn_fully_connected_per_ch_s8_batch_riscv_pie(const int8_t *input_data,
                                        const int32_t input_offset,
                                        const uint16_t row_len,
                                        const int8_t *filter_data,
                                        const int32_t filter_offset,
                                        const int32_t *bias,
                                        int8_t *out_data,
                                        const uint16_t out_channels,
                                        const int32_t out_offset,
                                        const int32_t *out_shift,
                                        const int32_t *out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max,
                                        const int32_t batches);
#if defined(CONFIG_IDF_TARGET_ESP32P4)
#if ESP_NN_DUAL_CORE_SUPPORTED
/* Output count only. At or above the floor, the split function claims the
 * worker and either splits or runs the single-core kernel. Below the floor
 * this calls the kernel directly. S31 keeps the macros below and does not
 * enter this gate. */
static inline __attribute__((always_inline)) void esp_nn_fully_connected_s8(const int8_t *input_data,
                                        const int32_t input_offset,
                                        const uint16_t row_len,
                                        const int8_t *filter_data,
                                        const int32_t filter_offset,
                                        const int32_t *bias,
                                        int8_t *out_data,
                                        const uint16_t out_channels,
                                        const int32_t out_offset,
                                        const int32_t out_shift,
                                        const int32_t out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max)
{
    if (out_channels >= ESP_NN_FC_DUAL_MIN_OUT) {
        esp_nn_fc_split_s8(input_data, input_offset, row_len, filter_data,
                filter_offset, bias, out_data, out_channels, out_offset,
                out_shift, out_mult, activation_min, activation_max);
        return;
    }
    esp_nn_fully_connected_s8_riscv_pie(input_data, input_offset, row_len, filter_data,
            filter_offset, bias, out_data, out_channels, out_offset, out_shift,
            out_mult, activation_min, activation_max);
}
static inline __attribute__((always_inline)) void esp_nn_fully_connected_per_ch_s8(const int8_t *input_data,
                                        const int32_t input_offset,
                                        const uint16_t row_len,
                                        const int8_t *filter_data,
                                        const int32_t filter_offset,
                                        const int32_t *bias,
                                        int8_t *out_data,
                                        const uint16_t out_channels,
                                        const int32_t out_offset,
                                        const int32_t *out_shift,
                                        const int32_t *out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max)
{
    if (out_channels >= ESP_NN_FC_DUAL_MIN_OUT) {
        esp_nn_fc_split_per_ch_s8(input_data, input_offset, row_len, filter_data,
                filter_offset, bias, out_data, out_channels, out_offset,
                out_shift, out_mult, activation_min, activation_max);
        return;
    }
    esp_nn_fully_connected_per_ch_s8_riscv_pie(input_data, input_offset, row_len,
            filter_data, filter_offset, bias, out_data, out_channels, out_offset,
            out_shift, out_mult, activation_min, activation_max);
}
#else
#define esp_nn_fully_connected_s8 esp_nn_fully_connected_s8_riscv_pie
#define esp_nn_fully_connected_per_ch_s8 esp_nn_fully_connected_per_ch_s8_riscv_pie
#endif
void esp_nn_fc_batch_s8_riscv_pie(const int8_t *input_data,
                                  const int32_t input_offset,
                                  const uint16_t row_len,
                                  const int8_t *filter_data,
                                  const int32_t filter_offset,
                                  const int32_t *bias,
                                  int8_t *out_data,
                                  const uint16_t out_channels,
                                  const int32_t out_offset,
                                  const int32_t *out_shift,
                                  const int32_t *out_mult,
                                  const int32_t activation_min,
                                  const int32_t activation_max,
                                  const int32_t batches);
#if ESP_NN_DUAL_CORE_SUPPORTED
void esp_nn_fc_batch_n_split_riscv_pie(const int8_t *input_data,
                                       const int32_t input_offset,
                                       const uint16_t row_len,
                                       const int8_t *filter_data,
                                       const int32_t filter_offset,
                                       const int32_t *bias,
                                       int8_t *out_data,
                                       const uint16_t out_channels,
                                       const int32_t out_offset,
                                       const int32_t *out_shift,
                                       const int32_t *out_mult,
                                       const int32_t activation_min,
                                       const int32_t activation_max,
                                       const int32_t batches);
#endif
/* Same arrangement as the batch-1 gate above. Below the floor this calls the
 * batch kernel directly and does not claim the worker. At or above the floor
 * the split claims the worker, or runs that kernel if the worker is missing
 * or busy. S31 keeps the macro below and does not enter this gate. */
static inline __attribute__((always_inline)) void esp_nn_fully_connected_per_ch_s8_batch(
        const int8_t *input_data, const int32_t input_offset, const uint16_t row_len,
        const int8_t *filter_data, const int32_t filter_offset, const int32_t *bias,
        int8_t *out_data, const uint16_t out_channels, const int32_t out_offset,
        const int32_t *out_shift, const int32_t *out_mult,
        const int32_t activation_min, const int32_t activation_max, const int32_t batches)
{
    if (batches == 1) {
        esp_nn_fully_connected_per_ch_s8(input_data, input_offset, row_len,
                filter_data, filter_offset, bias, out_data, out_channels,
                out_offset, out_shift, out_mult, activation_min, activation_max);
        return;
    }
#if ESP_NN_DUAL_CORE_SUPPORTED
    if (batches > 1 && out_channels >= ESP_NN_FC_BATCH_DUAL_MIN_OUT &&
            esp_nn_fc_p4_batch_dual_row_ok(row_len, batches)) {
        esp_nn_fc_batch_n_split_riscv_pie(input_data, input_offset, row_len,
                filter_data, filter_offset, bias, out_data, out_channels,
                out_offset, out_shift, out_mult, activation_min, activation_max,
                batches);
        return;
    }
#endif
    esp_nn_fc_batch_s8_riscv_pie(input_data, input_offset, row_len, filter_data,
            filter_offset, bias, out_data, out_channels, out_offset, out_shift,
            out_mult, activation_min, activation_max, batches);
}
/* Keep esp_nn.h from aliasing this name to the ANSI kernel. S31 keeps its macro. */
#define esp_nn_fully_connected_per_ch_s8_batch esp_nn_fully_connected_per_ch_s8_batch
#else
#define esp_nn_fully_connected_s8 esp_nn_fully_connected_s8_riscv_pie
#define esp_nn_fully_connected_per_ch_s8 esp_nn_fully_connected_per_ch_s8_riscv_pie
#define esp_nn_fully_connected_per_ch_s8_batch esp_nn_fully_connected_per_ch_s8_batch_riscv_pie
#endif

void esp_nn_fully_connected_per_ch_s8_batch_scratch_riscv_pie(const int8_t *input_data,
                                    const int32_t input_offset,
                                    const uint16_t row_len,
                                    const int8_t *filter_data,
                                    const int32_t filter_offset,
                                    const int32_t *bias,
                                    int8_t *out_data,
                                    const uint16_t out_channels,
                                    const int32_t out_offset,
                                    const int32_t *out_shift,
                                    const int32_t *out_mult,
                                    const int32_t activation_min,
                                    const int32_t activation_max,
                                    const int32_t batches,
                                    void *scratch,
                                    size_t scratch_size);
#define esp_nn_fully_connected_per_ch_s8_batch_scratch \
        esp_nn_fully_connected_per_ch_s8_batch_scratch_riscv_pie

int32_t esp_nn_get_softmax_scratch_size_riscv_pie(const int32_t width, const int32_t height);
void esp_nn_set_softmax_scratch_buf_riscv_pie(void *buffer);
void esp_nn_softmax_s8_riscv_pie(const int8_t *input_data,
                                const int32_t height,
                                const int32_t width,
                                const int32_t mult,
                                const int32_t shift,
                                const int32_t diff_min,
                                int8_t *output_data);
#define esp_nn_get_softmax_scratch_size esp_nn_get_softmax_scratch_size_riscv_pie
#define esp_nn_set_softmax_scratch_buf esp_nn_set_softmax_scratch_buf_riscv_pie
#define esp_nn_softmax_s8 esp_nn_softmax_s8_riscv_pie

#define esp_nn_get_logistic_s8_scratch_size esp_nn_get_logistic_s8_scratch_size_ansi
#define esp_nn_logistic_s8_prepare esp_nn_logistic_s8_prepare_ansi
#define esp_nn_logistic_s8 esp_nn_logistic_s8_ansi
