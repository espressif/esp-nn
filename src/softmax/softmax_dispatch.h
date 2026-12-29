/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Shared softmax LUT fill and dual-core gating.
 *
 * The per-layer exponential tables depend only on (mult, shift, diff_min),
 * so one core fills them and both cores read them. Each row then has its own
 * maximum, sum and scale: the two cores never write the same output byte and
 * never update the tables.
 *
 * A shape uses the worker only when every gate passes, the worker is free,
 * and scratch holds the LUTs. ESP32-S3: at least 2 rows and 1024 elements.
 * ESP32-P4: at least 2 rows and 512 elements. A single row stays on the
 * calling core.
 *
 * These thresholds come from a cycle sweep of the post-#59 single-core
 * kernel against this split, in one binary, on ESP32-S3 revision v0.2 at
 * 240 MHz and ESP32-P4 revision v3.2 at 400 MHz, ESP-IDF v6.1. The sweep
 * covered 902 ESP32-S3 shapes and 906 ESP32-P4 shapes, with inputs and
 * scratch in internal RAM and in PSRAM. No shape that split was slower.
 * The slowest split was 3x384 in PSRAM at 1.10x on the S3, and 3x192 in
 * PSRAM at 1.04x on the P4. Most split shapes were at least 1.10x. The
 * gate does not promise that result.
 */

#pragma once

#include "softmax_common.h"
#include "softmax_scratch.h"
#include <esp_nn_multicore.h>

#include <stddef.h>
#include <stdint.h>
#include "sdkconfig.h"

#define ESP_NN_SOFTMAX_ACCUM_BITS 12

#if CONFIG_IDF_TARGET_ESP32S3
#define ESP_NN_SOFTMAX_DUAL_MIN_ELEMS 1024
#else
#define ESP_NN_SOFTMAX_DUAL_MIN_ELEMS 512
#endif

typedef struct {
    const int8_t *in;
    int8_t *out;
    const int32_t *exp_lut;
    const int32_t *exp_sum_lut;
    int32_t width;
    int32_t rows;
    int32_t diff_min;
} esp_nn_softmax_slice_t;

#if ESP_NN_DUAL_CORE_SUPPORTED && \
    defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) && \
    ESP_NN_TEST_SOFTMAX_WORKER_COUNTER
/* Incremented on the worker each time a softmax slice runs there. Tests
 * read it to confirm a split actually left the calling core. */
extern volatile uint32_t esp_nn_softmax_worker_slices;
#endif

/* Make LUT and job stores visible to the other core before it runs. */
static inline void esp_nn_softmax_publish(void)
{
#if defined(__XTENSA__)
    asm volatile("memw" ::: "memory");
#elif defined(__riscv)
    asm volatile("fence w,rw" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

static inline void esp_nn_softmax_fill_luts(int32_t *exp_lut, int32_t *exp_sum_lut,
                                            int32_t mult, int32_t shift, int32_t diff_min)
{
    const int32_t mask = (int32_t) (1u << shift);
    for (int32_t d = 0; d < ESP_NN_SOFTMAX_LUT_ENTRIES; d++) {
        const int32_t diff = -d;
        if (diff >= diff_min) {
            const int32_t rescaled = SAT_HIGH_MUL(diff * mask, mult);
            exp_lut[d] = esp_nn_exp_on_negative_values(rescaled);
            exp_sum_lut[d] = DIV_POW2(exp_lut[d], ESP_NN_SOFTMAX_ACCUM_BITS);
        } else {
            exp_lut[d] = 0;
            exp_sum_lut[d] = 0;
        }
    }
}

/* True when this shape should be offered to the worker. The caller still
 * has to claim the worker; a refusal falls back to one core. */
static inline int esp_nn_softmax_want_dual(int32_t height, int32_t width)
{
#if !ESP_NN_DUAL_CORE_SUPPORTED
    (void) height;
    (void) width;
    return 0;
#else
    if (height < 2 || width < 1) {
        return 0;
    }
    if ((int64_t) height * (int64_t) width < ESP_NN_SOFTMAX_DUAL_MIN_ELEMS) {
        return 0;
    }
    return 1;
#endif
}
