/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>
#include <esp_nn_multicore.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(CONFIG_NN_OPTIMIZED) && (defined(CONFIG_IDF_TARGET_ESP32S3) || \
    defined(CONFIG_IDF_TARGET_ESP32P4))
/* Batch-1 direct FC. Where dual-core FC is supported, the public names are
 * static inline gates in the target header. At or above the floor, with the
 * worker claimed, each core runs the original kernel on its own outputs and
 * the gate does not run again. Below the floor the gate does not claim the
 * worker. A missing or busy worker stays on the original kernel. With
 * esp_nn_dual_core_enable(), split when K >= 24 && N >= 192 on S3 and
 * N >= 192 on P4. P4 has no row minimum.
 * No upper bounds or dimension divisibility requirements. S31 retains its original
 * public APIs and is not routed through this gate.
 * Both zero and nonzero input offsets are supported. The scratch-enabled
 * 1x1 route separately requires a zero filter offset, not a zero input offset.
 * S3/P4 no-scratch batch APIs also use this path for batches == 1.
 * Scratch-enabled APIs retain production 1x1 eligibility for all batches.
 * When 1x1 is rejected, a batch of 1 reaches this path from the public
 * batch entry. Larger no-scratch batches may split output channels.
 * Existing buffer/alignment requirements of the underlying FC still apply.
 */
#if defined(CONFIG_IDF_TARGET_ESP32S3)
#define ESP_NN_FC_DUAL_MIN_ROW 24
#define ESP_NN_FC_DUAL_MIN_OUT 192
#elif defined(CONFIG_IDF_TARGET_ESP32P4)
/* P4 batch-1 gate measured on rev v3.2 at 400 MHz. No row minimum.
 * Per-tensor rows of 32, 48, and 64 were slower on two cores at 128
 * outputs. Every measured row was at least as fast on two cores at
 * 192 outputs. S31 retains its original dispatch. */
#define ESP_NN_FC_DUAL_MIN_OUT 192
#endif
/* Batched FC, two or more rows. Separate from the batch-1 floor above.
 * At 32 outputs and above, the measured splits win on internal RAM.
 * Two P4 shapes do not: 3x96x32 at filter offset 0, and 4x8x32. */
#define ESP_NN_FC_BATCH_DUAL_MIN_OUT 32
#if defined(CONFIG_IDF_TARGET_ESP32P4)
/* P4 batched split row floor. A row of 16 or longer may split from a
 * batch of 2. From a batch of 4, a row of 8 to 15 may split too. Batch 2
 * and 3 keep the row floor of 16. Rows shorter than 8 stay on one core. */
#define ESP_NN_FC_BATCH_DUAL_MIN_ROW 16
#define ESP_NN_FC_BATCH_DUAL_SHORT_MIN_ROW 8
#define ESP_NN_FC_BATCH_DUAL_SHORT_MIN_BATCH 4

static inline __attribute__((always_inline)) int esp_nn_fc_p4_batch_dual_row_ok(uint16_t row_len, int32_t batches)
{
    if (row_len >= ESP_NN_FC_BATCH_DUAL_MIN_ROW) {
        return 1;
    }
    return batches >= ESP_NN_FC_BATCH_DUAL_SHORT_MIN_BATCH &&
            row_len >= ESP_NN_FC_BATCH_DUAL_SHORT_MIN_ROW;
}
#endif

#if ESP_NN_DUAL_CORE_SUPPORTED
/* Caller already passed the floor. Claims the worker and splits, or runs
 * the single-core kernel when the worker is missing, busy, or the launch
 * is refused. */
void esp_nn_fc_split_s8(
    const int8_t *input_data, int32_t input_offset, uint16_t row_len,
    const int8_t *filter_data, int32_t filter_offset, const int32_t *bias,
    int8_t *out_data, uint16_t out_channels, int32_t out_offset,
    int32_t out_shift, int32_t out_mult, int32_t activation_min, int32_t activation_max);
void esp_nn_fc_split_per_ch_s8(
    const int8_t *input_data, int32_t input_offset, uint16_t row_len,
    const int8_t *filter_data, int32_t filter_offset, const int32_t *bias,
    int8_t *out_data, uint16_t out_channels, int32_t out_offset,
    const int32_t *out_shift, const int32_t *out_mult, int32_t activation_min, int32_t activation_max);
#endif /* ESP_NN_DUAL_CORE_SUPPORTED */

#endif /* optimized S3/P4 */

#ifdef __cplusplus
}
#endif
