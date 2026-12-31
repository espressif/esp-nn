/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * ESP32-S3 optimized softmax with SIMD find-max for width >= 16.
 *
 * The exponential LUTs are filled once on the calling core. When the shape
 * clears the dual-core gates, rows [0, split) stay here and rows
 * [split, height) run on the worker. Both cores read the same LUTs. The
 * scratch size is unchanged: no second table and no per-core buffer.
 */

#include <stddef.h>
#include "softmax_dispatch.h"
#include "esp_nn_scratch_ptr.h"
#include <esp_nn_ansi_headers.h>

ESP_NN_SCRATCH_PTR(int32_t *, scratch_buf_s3);

#if ESP_NN_DUAL_CORE_SUPPORTED && \
    defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) && \
    ESP_NN_TEST_SOFTMAX_WORKER_COUNTER
volatile uint32_t esp_nn_softmax_worker_slices;
#endif

void esp_nn_set_softmax_scratch_buf_esp32s3(void *buffer)
{
    ESP_NN_SCRATCH_SET(scratch_buf_s3, (int32_t *) buffer);
}

/* Find max of int8 array: SIMD for len >= 32, scalar for smaller */
static inline int8_t find_max_s8(const int8_t *data, int32_t len)
{
    int8_t m = -128;
    int32_t idx = 0;

#if defined(__XTENSA__)
    if (len >= 32 && (((uintptr_t)data & 15) == 0)) {
        /* Use ee.vmax.s8 for 16 elements/cycle. ee.vld.128 requires a
         * 16-byte-aligned address on the S3: rows whose stride is not a
         * multiple of 16 (e.g. a softmax over width 36) start unaligned
         * and must take the scalar path or the loaded lanes are wrong. */
        int8_t tmp_buf[16] __attribute__((aligned(16)));
        const int8_t *ptr = data;
        int8_t *buf_ptr = tmp_buf;
        int32_t simd_len = len & ~15; /* round down to multiple of 16 */

        asm volatile (
            "ee.vld.128.ip  q0, %[ptr], 16          \n\t" /* q0 = running max */
            "movi.n %[idx], 16                       \n\t"
            "j      2f                               \n\t"
            "1:                                      \n\t"
            "ee.vld.128.ip  q1, %[ptr], 16           \n\t"
            "ee.vmax.s8     q0, q0, q1               \n\t"
            "addi   %[idx], %[idx], 16               \n\t"
            "2:                                      \n\t"
            "blt    %[idx], %[slen], 1b              \n\t"
            /* Store vector max to tmp_buf for horizontal reduction */
            "ee.vst.128.ip  q0, %[buf], 16           \n\t"
            : [idx] "+r"(idx), [ptr] "+r"(ptr), [buf] "+r"(buf_ptr)
            : [slen] "r"(simd_len)
            : "memory"
        );

        /* Horizontal reduction of 16 max values */
        for (int i = 0; i < 16; i++) {
            if (tmp_buf[i] > m) m = tmp_buf[i];
        }
        idx = simd_len;
    }
#endif

    /* Scalar for remainder or small arrays */
    for (; idx < len; idx++) {
        if (data[idx] > m) m = data[idx];
    }
    return m;
}

/* Shared by the caller and the worker. noinline so the SIMD body,
 * including its local asm labels, is emitted once. */
static __attribute__((noinline))
void softmax_s3_rows(const int8_t *in_ptr, int8_t *out_ptr, int32_t rows,
                     int32_t width, const int32_t *exp_lut, const int32_t *exp_sum_lut,
                     int32_t diff_min)
{
    for (int32_t row_idx = 0; row_idx < rows; row_idx++) {
        /* Phase 1: Find max */
        int8_t max_in_row = find_max_s8(in_ptr, width);

        /* Phase 2: Sum the (precomputed) exp values */
        int32_t sum_of_exps;
        if (width <= SOFTMAX_INT32_SUM_MAX_WIDTH) {
            int32_t sum = 0;
            for (int col = 0; col < width; col++) {
                sum += exp_sum_lut[max_in_row - in_ptr[col]];
            }
            sum_of_exps = sum;
        } else {
            int64_t sum = 0; /* 4096 values at the maximum pass INT32_MAX */
            for (int col = 0; col < width; col++) {
                sum += exp_sum_lut[max_in_row - in_ptr[col]];
            }
            sum_of_exps = esp_nn_softmax_clamp_sum(sum);
        }

        /* Phase 3: Compute normalization scale */
        const int32_t headroom_plus1 = esp_nn_clz32((uint32_t) sum_of_exps);
        const int32_t shifted_scale = ONE_OVER_ONE_X((int32_t) ((uint32_t) sum_of_exps << headroom_plus1) - INT32_MIN);
        const int32_t bits_over_unit = ESP_NN_SOFTMAX_ACCUM_BITS - headroom_plus1 + 31 - 8;

        /* Phase 4: Normalize and output, unrolled 4x for reduced loop overhead */
        int col = 0;
        for (; col + 3 < width; col += 4) {
            for (int k = 0; k < 4; k++) {
                int32_t input_diff = in_ptr[col + k] - max_in_row;
                if (input_diff >= diff_min) {
                    int32_t exp_raw = exp_lut[-input_diff];
                    const int32_t shifted_output = SAT_HIGH_MUL(shifted_scale, exp_raw);
                    const int32_t result = SOFTMAX_DIV_POW2(shifted_output, bits_over_unit) - 128;
                    out_ptr[col + k] = (int8_t) esp_nn_saturate8(result);
                } else {
                    out_ptr[col + k] = -128;
                }
            }
        }
        /* Remainder */
        for (; col < width; col++) {
            int32_t input_diff = in_ptr[col] - max_in_row;
            if (input_diff >= diff_min) {
                int32_t exp_raw = exp_lut[-input_diff];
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
static void softmax_s3_worker(void *arg)
{
    esp_nn_softmax_slice_t *j = (esp_nn_softmax_slice_t *) arg;
#if defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) && ESP_NN_TEST_SOFTMAX_WORKER_COUNTER
    esp_nn_softmax_worker_slices++;
#endif
    softmax_s3_rows(j->in, j->out, j->rows, j->width, j->exp_lut, j->exp_sum_lut, j->diff_min);
}
#endif

void esp_nn_softmax_s8_esp32s3(const int8_t *input_data,
                                const int32_t height,
                                const int32_t width,
                                const int32_t mult,
                                const int32_t shift,
                                const int32_t diff_min,
                                int8_t *output_data)
{
    int32_t *const scratch = ESP_NN_SCRATCH_GET(scratch_buf_s3);
    if (scratch == NULL) {
        /* No scratch: compute via the reference path instead of silently
         * writing nothing. */
        esp_nn_softmax_s8_ansi(input_data, height, width, mult, shift,
                               diff_min, output_data);
        return;
    }

    /* input_diff = in - max is confined to [-255, 0] and the quantization
     * constants are per-layer, so exp has at most 256 distinct values:
     * evaluate them once (identical arithmetic to the per-element path, so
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
        /* LUT and job stores are visible to the worker before it starts. */
        esp_nn_softmax_publish();
        if (esp_nn_dual_core_run(softmax_s3_worker, &job)) {
            dual = 1;
        } else {
            esp_nn_dual_core_end();
        }
    }
    softmax_s3_rows(input_data, output_data, dual ? split : height, width,
                    exp_lut, exp_sum_lut, diff_min);
    if (dual) {
        esp_nn_dual_core_wait();
        esp_nn_dual_core_end();
    }
#else
    softmax_s3_rows(input_data, output_data, height, width, exp_lut, exp_sum_lut, diff_min);
#endif
    (void) dual;
    (void) split;
}
