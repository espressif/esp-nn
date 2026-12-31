/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Softmax LUT length and scratch size shared by the S3 and PIE kernels
 * and by the host-buildable getters. Keep this header free of sdkconfig.h.
 */

#pragma once

#define ESP_NN_SOFTMAX_LUT_ENTRIES 256

/* Two per-layer LUTs (raw exp + accumulation-scaled exp), plus 16 bytes
 * of alignment slack. */
#define ESP_NN_SOFTMAX_SCRATCH_BYTES (2 * ESP_NN_SOFTMAX_LUT_ENTRIES * 4 + 16)
