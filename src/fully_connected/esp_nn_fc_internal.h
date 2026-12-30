/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* Private to the fully connected sources. Not part of esp_nn.h. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#endif

#if defined(CONFIG_NN_OPTIMIZED) && (defined(CONFIG_IDF_TARGET_ESP32S3) || \
        defined(CONFIG_IDF_TARGET_ESP32P4) || defined(CONFIG_IDF_TARGET_ESP32S31))
#define ESP_NN_FC_BATCH_VIA_CONV 1

/* Install buf as the convolution scratch pointer for one call, and remember
 * the pointer that was already there. The S3 preferred buffer stays set. */
#if defined(CONFIG_IDF_TARGET_ESP32S3)
void esp_nn_conv_scratch_borrow_esp32s3(void *buf, void **scratch);
void esp_nn_conv_scratch_restore_esp32s3(void *scratch);
#define esp_nn_conv_scratch_borrow esp_nn_conv_scratch_borrow_esp32s3
#define esp_nn_conv_scratch_restore esp_nn_conv_scratch_restore_esp32s3
#else
void esp_nn_conv_scratch_borrow_riscv_pie(void *buf, void **scratch);
void esp_nn_conv_scratch_restore_riscv_pie(void *scratch);
#define esp_nn_conv_scratch_borrow esp_nn_conv_scratch_borrow_riscv_pie
#define esp_nn_conv_scratch_restore esp_nn_conv_scratch_restore_riscv_pie
#endif

/* Measured ESP32-S3 floors. One core beats the S3 fully connected kernel
 * from batch 3, input 8, and output 8. Batch 1 and 2 are faster only when
 * the shared 1x1 kernel splits across both cores: the row length is a
 * multiple of 8, filter bytes are above 24 KiB, and there are at least 32
 * outputs. The filter and output numbers match the split in
 * esp_nn_conv_esp32s3.c. esp_nn_dual_core_active() means the worker exists.
 * That kernel still runs the same shape on one core when its worker scratch
 * does not fit, or when esp_nn_dual_core_begin() refuses a nested call or a
 * call already on the worker's core. Those one-core shapes lose to fully
 * connected. This gate cannot see that refusal. */
enum {
    ESP_NN_FC_S3_MIN_BATCH = 3,
    ESP_NN_FC_S3_MIN_ROW = 8,
    ESP_NN_FC_S3_MIN_OUT = 8,
    ESP_NN_FC_S3_DUAL_MIN_OUT = 32,
    ESP_NN_FC_S3_DUAL_MIN_FILTER_BYTES = 24 * 1024,
};

/* ESP32-P4 floors. A row shorter than 8 or fewer than 4 outputs stay off
 * this path. On one core the 1x1 wins from a batch of 16: that is one
 * 16-pixel batch of the PIE 1x1, and smaller batches lose to the
 * weight-stationary fully connected kernel. With the worker active the
 * same batch of 16 holds when the row is at least 16, because below that
 * batch the two-core fully connected split is faster. A shorter row never
 * takes that split, so a batch of 4 with at least 32 outputs stays on the
 * 1x1. Long rows checked on a rev v3.2 board at 400 MHz; the short-row
 * case on a rev v3.1 board at 400 MHz.
 *
 * ESP32-S31 uses the same PIE kernels and these floors. It was not swept:
 * no S31 board was available. The P4 numbers are the starting point, and a
 * sweep there is the right next check. A floor that does not match the S31
 * only selects the other kernel. The output is the same, and the call can
 * be slower than that other kernel. */
enum {
    ESP_NN_FC_P4_MIN_BATCH = 16,
    ESP_NN_FC_P4_DUAL_MIN_BATCH = 4,
    ESP_NN_FC_P4_DUAL_MIN_OUT = 32,
    ESP_NN_FC_P4_DUAL_MAX_ROW = 16,
    ESP_NN_FC_P4_MIN_ROW = 8,
    ESP_NN_FC_P4_MIN_OUT = 4,
};

/* Whether a dual-core worker can exist on this target and configuration.
 * The Linux getter build defines the CONFIG_ macros but not ESP_PLATFORM,
 * so ESP_NN_DUAL_CORE_SUPPORTED, which needs ESP_PLATFORM, is 0 there. */
#if !defined(CONFIG_FREERTOS_UNICORE) && \
        (defined(CONFIG_IDF_TARGET_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32P4))
#define ESP_NN_FC_WORKER_POSSIBLE 1
#else
#define ESP_NN_FC_WORKER_POSSIBLE 0
#endif

/* Performance only: the per-chip floor from the board sweeps. dual says
 * whether the worker counts as active. Target-free, so the scratch getter
 * also builds on Linux. */
static inline int esp_nn_fc_conv_shape_wins(int32_t batches, uint16_t row_len,
                                            uint16_t out_channels, int dual)
{
#if defined(CONFIG_IDF_TARGET_ESP32S3)
    if (row_len < ESP_NN_FC_S3_MIN_ROW) {
        return 0;
    }
    if (batches >= ESP_NN_FC_S3_MIN_BATCH &&
            out_channels >= ESP_NN_FC_S3_MIN_OUT) {
        return 1;
    }
    return dual && batches >= 1 && batches < ESP_NN_FC_S3_MIN_BATCH &&
            (row_len & 7) == 0 &&
            out_channels >= ESP_NN_FC_S3_DUAL_MIN_OUT &&
            (uint32_t) row_len * (uint32_t) out_channels >
                (uint32_t) ESP_NN_FC_S3_DUAL_MIN_FILTER_BYTES;
#else
    if (row_len < ESP_NN_FC_P4_MIN_ROW || out_channels < ESP_NN_FC_P4_MIN_OUT) {
        return 0;
    }
    if (batches >= ESP_NN_FC_P4_MIN_BATCH) {
        return 1;
    }
    return dual && batches >= ESP_NN_FC_P4_DUAL_MIN_BATCH &&
            out_channels >= ESP_NN_FC_P4_DUAL_MIN_OUT &&
            row_len < ESP_NN_FC_P4_DUAL_MAX_ROW;
#endif
}

/* Returns 1 when esp_nn_fc_per_ch_s8_batch_via_conv can take this shape
 * with the worker active or not, and 0 when it never does. The scratch
 * getter uses it: a layer is sized before the worker starts. Targets and
 * configurations without a worker never count it. */
static inline int esp_nn_fc_batch_via_conv_possible(int32_t batches, uint16_t row_len,
                                                    uint16_t out_channels)
{
    return batches <= UINT16_MAX &&
            esp_nn_fc_conv_shape_wins(batches, row_len, out_channels,
                                      ESP_NN_FC_WORKER_POSSIBLE);
}

/* Returns 1 when the batch was evaluated as a 1x1 convolution.
 * A nonzero weight zero-point, a shape below the per-chip performance floor,
 * batches above UINT16_MAX, an unaligned input or filter (or output on
 * S3), or a scratch buffer that is missing, unaligned or smaller than this
 * 1x1 shape needs returns 0 and leaves out_data untouched. The convolution
 * scratch pointer is not consulted. */
int esp_nn_fc_per_ch_s8_batch_via_conv(const int8_t *input_data,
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
#endif
