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

#include <stddef.h>
#include <stdint.h>

#include <common_functions.h>
#include <esp_nn.h>
#include "esp_nn_fc_internal.h"

void esp_nn_fully_connected_s8_ansi(const int8_t *input_data,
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
    for (int32_t out_c = 0; out_c < out_channels; ++out_c) {
        int32_t result = 0;
        for (int32_t data_idx = 0; data_idx < row_len; data_idx++) {
            int32_t filter_index = row_len * out_c + data_idx;
            int32_t input_val = input_data[data_idx];
            int32_t filter_val = filter_data[filter_index];
            result += (filter_val + filter_offset) * (input_val + input_offset);
        }
        if (bias) {
            result += bias[out_c];
        }
        result = esp_nn_multiply_by_quantized_mult(result, out_mult, out_shift);
        result += out_offset;
        result = max(result, activation_min);
        result = min(result, activation_max);
        out_data[out_c] = (int8_t) result;
    }
}

void esp_nn_fully_connected_per_ch_s8_ansi(const int8_t *input_data,
                                    const int32_t input_offset,
                                    const uint16_t row_len,
                                    const int8_t *filter_data,
                                    const int32_t filter_offset,
                                    const int32_t *bias,
                                    int8_t *out_data,
                                    const uint16_t out_channels,
                                    const int32_t out_offset,
                                    const int32_t* out_shift,
                                    const int32_t* out_mult,
                                    const int32_t activation_min,
                                    const int32_t activation_max)
{
    for (int32_t out_c = 0; out_c < out_channels; ++out_c) {
        int32_t result = 0;
        for (int32_t data_idx = 0; data_idx < row_len; data_idx++) {
            int32_t filter_index = row_len * out_c + data_idx;
            int32_t input_val = input_data[data_idx];
            int32_t filter_val = filter_data[filter_index];
            result += (filter_val + filter_offset) * (input_val + input_offset);
        }
        if (bias) {
            result += bias[out_c];
        }
        result = esp_nn_multiply_by_quantized_mult(result, out_mult[out_c], out_shift[out_c]);
        result += out_offset;
        result = max(result, activation_min);
        result = min(result, activation_max);
        out_data[out_c] = (int8_t) result;
    }
}

/* Portable reference for the batched per-channel FC API: loop the per-row
 * kernel. Optimized targets override the macro with a weight-stationary impl. */
void esp_nn_fully_connected_per_ch_s8_batch_ansi(const int8_t *input_data,
                                    const int32_t input_offset,
                                    const uint16_t row_len,
                                    const int8_t *filter_data,
                                    const int32_t filter_offset,
                                    const int32_t *bias,
                                    int8_t *out_data,
                                    const uint16_t out_channels,
                                    const int32_t out_offset,
                                    const int32_t* out_shift,
                                    const int32_t* out_mult,
                                    const int32_t activation_min,
                                    const int32_t activation_max,
                                    const int32_t batches)
{
    for (int32_t b = 0; b < batches; b++) {
        esp_nn_fully_connected_per_ch_s8_ansi(input_data + b * row_len, input_offset,
                                    row_len, filter_data, filter_offset, bias,
                                    out_data + b * out_channels, out_channels,
                                    out_offset, out_shift, out_mult,
                                    activation_min, activation_max);
    }
}

/* The 1x1 scratch formulas do not read the offsets or the activation, so
 * those fields are fixed. The batch count is the convolution height. A
 * shape the 1x1 path never takes gets 0: the batch kernel uses no scratch. */
int esp_nn_get_fc_batch_scratch_size(int32_t batches, uint16_t row_len,
                                     uint16_t out_ch)
{
    if (batches <= 0 || batches > UINT16_MAX || row_len == 0 || out_ch == 0) {
        return 0;
    }
#ifndef ESP_NN_FC_BATCH_VIA_CONV
    /* No 1x1 path on this target: the plain batch call takes no scratch. */
    return 0;
#else
    if (!esp_nn_fc_batch_via_conv_possible(batches, row_len, out_ch)) {
        return 0;
    }
#endif
    const data_dims_t input_dims = {
        .width = 1, .height = batches, .channels = row_len,
    };
    const data_dims_t filter_dims = {
        .width = 1, .height = 1, .channels = row_len,
    };
    const data_dims_t output_dims = {
        .width = 1, .height = batches, .channels = out_ch,
    };
    const conv_params_t conv_params = {
        .in_offset = 0,
        .out_offset = 0,
        .stride = { .width = 1, .height = 1 },
        .padding = { .width = 0, .height = 0 },
        .dilation = { .width = 1, .height = 1 },
        .activation = { .min = -128, .max = 127 },
    };
    return esp_nn_get_conv_scratch_size(&input_dims, &filter_dims,
                                        &output_dims, &conv_params);
}

/* The portable reference ignores the scratch buffer and loops the per-row
 * kernel, so it stays bit-exact with it. */
void esp_nn_fully_connected_per_ch_s8_batch_scratch_ansi(const int8_t *input_data,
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
                                    size_t scratch_size)
{
    (void) scratch;
    (void) scratch_size;
    esp_nn_fully_connected_per_ch_s8_batch_ansi(input_data, input_offset, row_len,
                                    filter_data, filter_offset, bias, out_data,
                                    out_channels, out_offset, out_shift, out_mult,
                                    activation_min, activation_max, batches);
}
