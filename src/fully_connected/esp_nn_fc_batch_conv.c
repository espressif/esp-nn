/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* Batched per-channel fully connected as a 1x1 convolution. Built for the
 * S3 and PIE targets. Each target takes that path only from its own floor.
 * The S3 floor is where the 1x1 kernel is the faster of the two. The P4
 * and S31 floor is the rev v3.2 sweep. */

#include <stddef.h>
#include <stdint.h>

#include "sdkconfig.h"
#include <common_functions.h>
#include <esp_nn.h>
#include <esp_nn_multicore.h>
#include "esp_nn_fc_internal.h"

/* The batch scratch getter counts the worker's floor only where it expects
 * a worker. Keep its condition in step with the worker's own. */
#if ESP_NN_DUAL_CORE_SUPPORTED && !ESP_NN_FC_WORKER_POSSIBLE
#error "the batch scratch getter does not count the dual-core worker"
#endif

/* The ANSI build (CONFIG_NN_ANSI_C) still compiles this file. */
#if ESP_NN_FC_BATCH_VIA_CONV

/* Performance only. The S3 1x1 fast path and its dual-core split store the
 * output 8 bytes at a time. Other outputs take the slower C path there,
 * which loses to the fully connected kernel. */
static int fc_out_aligned(const int8_t *out_data)
{
#if defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S3)
    return (((uintptr_t) out_data) & 7) == 0;
#else
    (void) out_data;
    return 1;
#endif
}

/* Performance only. Correctness checks stay in the caller. The worker is
 * queried only for the shapes that win just with it. */
static int fc_conv_shape_wins(int32_t batches, uint16_t row_len,
                              uint16_t out_channels)
{
    if (esp_nn_fc_conv_shape_wins(batches, row_len, out_channels, 0)) {
        return 1;
    }
    return esp_nn_fc_conv_shape_wins(batches, row_len, out_channels, 1) &&
            esp_nn_dual_core_active();
}

/* The buffer is usable when this 1x1 shape needs workspace, the pointer is
 * 16-byte aligned, and the length covers that workspace. */
static int fc_scratch_fits(int bytes, const void *scratch, size_t scratch_size)
{
    if (bytes <= 0 || scratch == NULL) {
        return 0;
    }
    return (((uintptr_t) scratch) & 15) == 0 &&
            scratch_size >= (size_t) bytes;
}

/* A per-channel batch with weight zero-point 0 is a 1x1 convolution:
 * height = batches, width = 1, in_ch = row_len, out_ch = out_channels.
 * Convolution supplies the second core when its own split applies, so
 * esp_nn_dual_core_enable() still has to have been called. The input
 * zero-point may be nonzero.
 *
 * Correctness: a nonzero weight zero-point stays on fully connected because
 * convolution has no weight-zero-point term. Batches above UINT16_MAX stay
 * there too: the S3 and PIE kernels store height in uint16_t, and this path
 * maps batches to that height. The input and filter pointers must be 8-byte
 * aligned. A scratch buffer that is missing, not 16-byte aligned, or
 * shorter than esp_nn_get_conv_scratch_size for this 1x1 shape also stays
 * on fully connected. The convolution scratch pointer is not read. For the
 * duration of the convolution call, that pointer is set to scratch and then
 * restored.
 *
 * Performance: fc_conv_shape_wins is the per-chip floor from the board
 * sweeps. On S3 the output must also be 8-byte aligned (fc_out_aligned).
 * The S3 fast assembly still requires channels % 8 inside the convolution
 * kernel and uses its existing fallback for other widths.
 * On S3, batch 1 and 2 require that multiple of 8 as well. A live worker
 * is also required, and the convolution can still decline the split and
 * finish on one core. On P4 and S31 a row shorter than 8 or fewer than 4
 * outputs stay on fully connected. Otherwise a batch of 16 takes the 1x1.
 * With the worker active, a row of at least 16 uses that same batch of 16.
 * A shorter row, a batch of 4, and at least 32 outputs take the 1x1 too. */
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
                                    size_t scratch_size)
{
    if (batches > UINT16_MAX ||
            filter_offset != 0 ||
            (((uintptr_t) input_data) & 7) != 0 ||
            (((uintptr_t) filter_data) & 7) != 0 ||
            !fc_out_aligned(out_data) ||
            !fc_conv_shape_wins(batches, row_len, out_channels)) {
        return 0;
    }

    const data_dims_t input_dims = {
        .width = 1, .height = batches, .channels = row_len,
    };
    const data_dims_t filter_dims = {
        .width = 1, .height = 1, .channels = row_len,
    };
    const data_dims_t output_dims = {
        .width = 1, .height = batches, .channels = out_channels,
    };
    const conv_params_t conv_params = {
        .in_offset = input_offset,
        .out_offset = out_offset,
        .stride = { .width = 1, .height = 1 },
        .padding = { .width = 0, .height = 0 },
        .dilation = { .width = 1, .height = 1 },
        .activation = { .min = activation_min, .max = activation_max },
    };
    const int scratch_need = esp_nn_get_conv_scratch_size(
            &input_dims, &filter_dims, &output_dims, &conv_params);
    if (!fc_scratch_fits(scratch_need, scratch, scratch_size)) {
        return 0;
    }
    quant_data_t quant = {
        .shift = (int32_t *) out_shift,
        .mult = (int32_t *) out_mult,
    };
    void *saved_scratch = NULL;
    esp_nn_conv_scratch_borrow(scratch, &saved_scratch);
    esp_nn_conv_s8(&input_dims, input_data, &filter_dims, filter_data, bias,
                   &output_dims, out_data, &conv_params, &quant);
    esp_nn_conv_scratch_restore(saved_scratch);
    return 1;
}

#endif /* ESP_NN_FC_BATCH_VIA_CONV */
