/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Softmax for s8 on the PIE targets (ESP32-P4 and ESP32-S31).
 *
 * The exponential LUTs are filled once on the calling core. On ESP32-P4,
 * when the shape clears the dual-core gates, rows [0, split) stay here and
 * rows [split, height) run on the worker. Both cores read the same LUTs.
 * ESP32-S31 compiles this file and stays single-core: dual-core support is
 * not enabled for that target. Scratch size is unchanged.
 */

#include <stddef.h>
#include "softmax_dispatch.h"
#include "esp_nn_scratch_ptr.h"
#include <common_functions.h>
#include <esp_nn_ansi_headers.h>
#include <limits.h>

ESP_NN_SCRATCH_PTR(int32_t *, p4_scratch_buf);

#if ESP_NN_DUAL_CORE_SUPPORTED && \
    defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) && \
    ESP_NN_TEST_SOFTMAX_WORKER_COUNTER
volatile uint32_t esp_nn_softmax_worker_slices;
#endif

void esp_nn_set_softmax_scratch_buf_riscv_pie(void *buffer)
{
    ESP_NN_SCRATCH_SET(p4_scratch_buf, (int32_t *) buffer);
}

/* Max of the groups * 16 int8 values at ptr, groups >= 1. */
static inline __attribute__((always_inline))
int32_t softmax_row_max_pie(const int8_t *ptr, int32_t groups)
{
    int32_t max_scalar;
    asm volatile (
        "mv     x30, %[ptr]              \n\t"
        "esp.vld.128.ip q0, x30, 16      \n\t"  /* load first 16, advance */
        "addi   %[cnt], %[cnt], -1       \n\t"  /* one group already loaded */
        "beqz   %[cnt], 2f               \n\t"
        /* for (k = 0; k < cnt; k++, p += 16) q0 = max(q0, p[0..15]); */
        ESP_NN_HWLOOP_BEGIN
        "esp.lp.setup 0, %[cnt], 1f      \n\t"
        "esp.vld.128.ip q1, x30, 16      \n\t"  /* load next 16, advance */
        ESP_NN_HWLOOP_LAST("esp.vmax.s8    q0, q0, q1", 3)  /* running max */
        ESP_NN_HWLOOP_END
        "2:                              \n\t"
        /* esp.* GPR operands must be one of x8-x15 or x24-x31 (P4 and S31) */
        "esp.max.s8.a   q0, x29          \n\t"  /* horizontal reduce */
        "mv     %[max], x29              \n\t"
        : [cnt] "+r"(groups), [max] "=r"(max_scalar)
        : [ptr] "r"(ptr)
        : "x29", "x30"
    );
    return max_scalar;
}

/* Shared by the caller and the worker. noinline so the PIE body,
 * including its local asm labels, is emitted once. ESP32-S31 has a
 * single call site, so it keeps the body inline. */
#if ESP_NN_DUAL_CORE_SUPPORTED
static __attribute__((noinline))
#else
static inline __attribute__((always_inline))
#endif
void softmax_pie_rows(const int8_t *in_ptr, int8_t *out_ptr, int32_t rows,
                      int32_t width, const int32_t *exp_lut, const int32_t *exp_sum_lut,
                      int32_t diff_min)
{
    for (int32_t row_idx = 0; row_idx < rows; row_idx++) {
        /* Phase 1: Find max in row using PIE vectorization.
         * Use auto-incrementing loads to avoid redundant mv per iteration. */
        int8_t max_in_row;
        if (width >= 16) {
            int32_t vec_count = (width >> 4);  /* number of 16-element groups */
            int32_t vec_processed = vec_count << 4;

#if ESP_NN_HWLOOP_MAX_COUNT < INT32_MAX
            /* One hardware loop runs groups - 1 times, so a chunk of
             * ESP_NN_HWLOOP_MAX_COUNT + 1 groups keeps it in range. */
            int32_t max_scalar = INT8_MIN;
            for (int32_t g = 0; g < vec_count; g += ESP_NN_HWLOOP_MAX_COUNT + 1) {
                const int32_t n = vec_count - g < ESP_NN_HWLOOP_MAX_COUNT + 1 ?
                                  vec_count - g : ESP_NN_HWLOOP_MAX_COUNT + 1;
                const int32_t m = softmax_row_max_pie(in_ptr + 16 * g, n);
                max_scalar = max(max_scalar, m);
            }
#else
            const int32_t max_scalar = softmax_row_max_pie(in_ptr, vec_count);
#endif
            max_in_row = (int8_t) max_scalar;

            /* Check remaining elements (< 16) */
            for (int32_t i = vec_processed; i < width; i++) {
                if (in_ptr[i] > max_in_row) max_in_row = in_ptr[i];
            }
        } else {
            max_in_row = in_ptr[0];
            for (int32_t col = 1; col < width; col++) {
                max_in_row = max(max_in_row, in_ptr[col]);
            }
        }

        /* Phase 2: Sum the (precomputed) exp values */
        int32_t sum_of_exps;
        if (width <= SOFTMAX_INT32_SUM_MAX_WIDTH) {
            int32_t sum = 0;
            for (int32_t col = 0; col < width; col++) {
                sum += exp_sum_lut[max_in_row - in_ptr[col]];
            }
            sum_of_exps = sum;
        } else {
            int64_t sum = 0; /* 4096 values at the maximum pass INT32_MAX */
            for (int32_t col = 0; col < width; col++) {
                sum += exp_sum_lut[max_in_row - in_ptr[col]];
            }
            sum_of_exps = esp_nn_softmax_clamp_sum(sum);
        }

        /* Phase 3: Normalize */
        const int32_t headroom_plus1 = esp_nn_clz32((uint32_t) sum_of_exps);
        const int32_t shifted_scale = ONE_OVER_ONE_X((int32_t) ((uint32_t) sum_of_exps << headroom_plus1) - INT32_MIN);
        const int32_t bits_over_unit = ESP_NN_SOFTMAX_ACCUM_BITS - headroom_plus1 + 31 - sizeof(int8_t) * 8;

        for (int32_t col = 0; col < width; col++) {
            const int32_t input_diff = in_ptr[col] - max_in_row;
            if (input_diff >= diff_min) {
                const int32_t exp_raw = exp_lut[-input_diff];
                const int32_t shifted_output = SAT_HIGH_MUL(shifted_scale, exp_raw);
                const int32_t result = SOFTMAX_DIV_POW2(shifted_output, bits_over_unit) - 128;
                out_ptr[col] = (int8_t) esp_nn_saturate8(result);
            } else {
                out_ptr[col] = -128;
            }
        }
        in_ptr  += width;
        out_ptr += width;
    }
}

#if ESP_NN_DUAL_CORE_SUPPORTED
static void softmax_pie_worker(void *arg)
{
    /* esp_nn_multicore.c sets the PIE CFG before this runs. */
    esp_nn_softmax_slice_t *j = (esp_nn_softmax_slice_t *) arg;
#if defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) && ESP_NN_TEST_SOFTMAX_WORKER_COUNTER
    esp_nn_softmax_worker_slices++;
#endif
    softmax_pie_rows(j->in, j->out, j->rows, j->width, j->exp_lut, j->exp_sum_lut, j->diff_min);
}
#endif

/**
 * Softmax for s8 optimized for ESP32-P4.
 * Phase 1 (find-max) uses PIE esp.vmax.s8 for 16 elements at a time.
 * Phases 2-3 (exp + normalize) use cached exp values in scratch buffer.
 */
void esp_nn_softmax_s8_riscv_pie(const int8_t *input_data,
                                const int32_t height,
                                const int32_t width,
                                const int32_t mult,
                                const int32_t shift,
                                const int32_t diff_min,
                                int8_t *output_data)
{
    ESP_NN_PIE_ENABLE();

    int32_t *const scratch = ESP_NN_SCRATCH_GET(p4_scratch_buf);
    if (scratch == NULL) {
        /* No scratch: compute via the reference path instead of silently
         * writing nothing. */
        esp_nn_softmax_s8_ansi(input_data, height, width, mult, shift,
                               diff_min, output_data);
        return;
    }

    /* input_diff = in - max is confined to [-255, 0] and the quantization
     * constants are per-layer, so exp has at most 256 distinct values:
     * evaluate them once (identical arithmetic to the per-element path,
     * bit-exact by construction) and index by max - in. exp_sum_lut holds
     * the accumulation-scaled value used for sum_of_exps. */
    int32_t *exp_lut = scratch;
    int32_t *exp_sum_lut = scratch + ESP_NN_SOFTMAX_LUT_ENTRIES;
    esp_nn_softmax_fill_luts(exp_lut, exp_sum_lut, mult, shift, diff_min);

    int dual = 0;
    int32_t split = height;

#if ESP_NN_DUAL_CORE_SUPPORTED
    esp_nn_softmax_slice_t job = { 0 };
    if (esp_nn_softmax_want_dual(height, width) && esp_nn_dual_core_begin()) {
        split = height / 2;
        job.in = input_data + (size_t) split * (size_t) width;
        job.out = output_data + (size_t) split * (size_t) width;
        job.exp_lut = exp_lut;
        job.exp_sum_lut = exp_sum_lut;
        job.width = width;
        job.rows = height - split;
        job.diff_min = diff_min;
        esp_nn_softmax_publish();
        if (esp_nn_dual_core_run(softmax_pie_worker, &job)) {
            dual = 1;
        } else {
            esp_nn_dual_core_end();
        }
    }
    softmax_pie_rows(input_data, output_data, dual ? split : height, width,
                     exp_lut, exp_sum_lut, diff_min);
    if (dual) {
        esp_nn_dual_core_wait();
        esp_nn_dual_core_end();
    }
#else
    softmax_pie_rows(input_data, output_data, height, width, exp_lut, exp_sum_lut, diff_min);
#endif
    (void) dual;
    (void) split;
}
