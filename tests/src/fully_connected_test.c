/*
 * SPDX-FileCopyrightText: 2020-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#include <esp_nn.h>
#include <esp_nn_multicore.h>
#include "esp_nn_fc_internal.h"
#include "test_utils.h"


void esp_nn_fully_connected_s8_test()
{
    /* prepare data */
    uint16_t row_len = 256 + 8 + 7; /* odd len to test unaligned+left-over */
    const int32_t max_out_ch = 16;
    const int32_t max_row_len = 271;
    uint16_t out_channels = 3;

    /* Use heap-allocated aligned buffers (matches TFLite real-world usage) */
    int8_t *input_orig = malloc(max_row_len + 16);
    int8_t *filter_orig = malloc(max_row_len * max_out_ch + 16);
    int8_t *out_c_orig = malloc(max_out_ch + 16);
    int8_t *out_opt_orig = malloc(max_out_ch + 16);
    if (!input_orig || !filter_orig || !out_c_orig || !out_opt_orig) {
        TEST_SKIP("%s allocations failed\n", __FUNCTION__);
        goto fc_s8_cleanup;
    }
    int8_t *input = (int8_t *)(((uint32_t)input_orig + 15) & ~15);
    int8_t *filter_data = (int8_t *)(((uint32_t)filter_orig + 15) & ~15);
    int8_t *output_c = (int8_t *)(((uint32_t)out_c_orig + 15) & ~15);
    int8_t *output_opt = (int8_t *)(((uint32_t)out_opt_orig + 15) & ~15);
    int32_t activation_min = -128;
    int32_t activation_max = 127;
    int32_t input_offset = 5; /* default non-zero, swept per iteration below */
    int32_t filter_offset = 0;
    int32_t out_shift = -10;
    int32_t out_offset = 5;
    int32_t out_mult = 0x59e492c4;
    /* sweep input_offset over realistic TFLite range incl. boundaries */
    const int32_t input_offsets[] = {0, 5, -1, 1, 127, -128, 110, 128};
    printf("\n######## Running %s ##########\n", __FUNCTION__);
    for (int itr = 0; itr < 15; itr++) {
        input_offset = input_offsets[itr % (int)(sizeof(input_offsets) / sizeof(input_offsets[0]))];
        /* TFLite weights are symmetric (filter_offset == 0) almost always;
         * a couple of iterations exercise the non-zero filter_offset SIMD path. */
        filter_offset = (itr == 9 || itr == 12) ? 5 : 0;
        switch (itr) {
        case 0:
            out_shift = -10;
            break;
        case 1:
            out_shift = SHIFT_MIN;
            break;
        case 2:
            out_shift = SHIFT_MAX;
            break;
        case 3:
            out_shift = 0;
            break;
        case 4:
            row_len = 1;
            out_channels = 16;
            out_shift = -10 + rand() % 5;
            break;
        case 5:
            row_len = 16;
            out_channels = 8;
            out_shift = -10 + rand() % 5;
            break;
        case 6:
            row_len = 8;
            out_channels = 8;
            out_shift = -10 + rand() % 5;
            break;
        case 7:
            row_len = 8;
            out_channels = 15;
            out_shift = -10 + rand() % 5;
            break;
        case 8:
            row_len = 8;
            out_channels = 1;
            out_shift = -10 + rand() % 5;
            break;
        default:
            row_len = rand() % 7 + 1;
            out_channels = 8;
            out_shift = -10 + rand() % 5;
            break;
        }
        /* After row_len is set. Clamped: INT32_MAX / 1 + more overflows. */
        {
            const int64_t m = (int64_t) INT32_MAX / row_len + rand() % INT16_MAX;
            out_mult = (int32_t) (m > INT32_MAX ? INT32_MAX : m);
        }
        if (itr == 0) {
            out_shift = SHIFT_MAX;
        }
        /* Generate input and filter data */
        for (int i = 0; i < row_len; ++i) {
            input[i] = rand() % 256 - 128;
        }
        for (int i = 0; i < row_len * out_channels; ++i) {
            filter_data[i] = rand() % 256 - 128;
        }

        /* enable profiler */
        profile_c_start();

        /* C function */
        esp_nn_fully_connected_s8_ansi(input, input_offset, row_len, filter_data, filter_offset,
                                    NULL, output_c, out_channels, out_offset, out_shift, out_mult,
                                    activation_min, activation_max);

        profile_c_end();
        profile_opt_start();

        /* Optimized function */
        esp_nn_fully_connected_s8(input, input_offset, row_len, filter_data, filter_offset,
                                NULL, output_opt, out_channels, out_offset, out_shift, out_mult,
                                activation_min, activation_max);

        /* disable profiler */
        profile_opt_end();

        bool ret = CHECK_EQUAL(output_c, output_opt, out_channels);
        if (ret == false) {
            TEST_FAIL("[%3d] failed\n", itr);
#if 0
            printf("Output: \n");
            PRINT_ARRAY_HEX(output_opt, out_channels, 1);
            printf("Expected: \n");
            PRINT_ARRAY_HEX(output_c, out_channels, 1);
            printf("Input:\n");
            PRINT_ARRAY_HEX(input, row_len, 1);
            printf("Filter data:\n");
            PRINT_ARRAY_HEX(filter_data, row_len, out_channels);
            printf("Out shift: %d\n", out_shift);
            printf("Out mult: %x\n", out_mult);
#endif
            goto fc_s8_cleanup;
        }
        TEST_PASS("[%3d] passed [row_len %"PRIu16", out_ch %"PRIu16", in_off %4"PRId32"]\n",
                  itr, row_len, out_channels, input_offset);
    }

fc_s8_cleanup:
    if (input_orig) {
        free(input_orig);
    }
    if (filter_orig) {
        free(filter_orig);
    }
    if (out_c_orig) {
        free(out_c_orig);
    }
    if (out_opt_orig) {
        free(out_opt_orig);
    }
}

void esp_nn_fully_connected_per_ch_s8_test()
{
    /* prepare data */
    uint16_t row_len = 256 + 8 + 7; /* odd len to test unaligned+left-over */
    const int32_t max_out_ch = 16;
    const int32_t max_row_len = 271;
    uint16_t out_channels = 3;

    /* Use heap-allocated aligned buffers (matches TFLite real-world usage) */
    int8_t *input_orig = malloc(max_row_len + 16);
    int8_t *filter_orig = malloc(max_row_len * max_out_ch + 16);
    int8_t *out_c_orig = malloc(max_out_ch + 16);
    int8_t *out_opt_orig = malloc(max_out_ch + 16);
    if (!input_orig || !filter_orig || !out_c_orig || !out_opt_orig) {
        TEST_SKIP("%s allocations failed\n", __FUNCTION__);
        goto fc_per_ch_s8_buffers_cleanup;
    }
    int8_t *input = (int8_t *)(((uint32_t)input_orig + 15) & ~15);
    int8_t *filter_data = (int8_t *)(((uint32_t)filter_orig + 15) & ~15);
    int8_t *output_c = (int8_t *)(((uint32_t)out_c_orig + 15) & ~15);
    int8_t *output_opt = (int8_t *)(((uint32_t)out_opt_orig + 15) & ~15);
    int32_t activation_min = -128;
    int32_t activation_max = 127;
    int32_t input_offset = 5; /* default non-zero, swept per iteration below */
    int32_t filter_offset = 0;
    int32_t out_offset = 7;

    int32_t* out_mult = NULL;
    int32_t* out_shift = NULL;

    const int32_t input_offsets[] = {0, 5, -1, 1, 127, -128, 110, 128};
    printf("\n######## Running %s ##########\n", __FUNCTION__);
    for (int itr = 0;  itr < 15; itr++) {
        input_offset = input_offsets[itr % (int)(sizeof(input_offsets) / sizeof(input_offsets[0]))];
        filter_offset = (itr == 9 || itr == 12) ? 5 : 0;
        int32_t out_shift_val = 0;
        switch (itr) {
        case 0:
            out_shift_val = -10;
            break;
        case 1:
            out_shift_val = SHIFT_MIN;
            break;
        case 2:
            out_shift_val = SHIFT_MAX;
            break;
        case 3:
            out_shift_val = 0;
            break;
        case 4:
            row_len = 1;
            out_channels = 16;
            break;
        case 5:
            row_len = 16;
            out_channels = 8;
            break;
        case 6:
            row_len = 8;
            out_channels = 8;
            break;
        case 7:
            row_len = 8;
            out_channels = 15;
            break;
        case 8:
            row_len = 8;
            out_channels = 1;
            break;
        default:
            row_len = rand() % 7 + 1;
            out_channels = 8;
            break;
        }

        out_mult = ESP_NN_TEST_ALLOC(out_channels * sizeof(int32_t));
        out_shift = ESP_NN_TEST_ALLOC(out_channels * sizeof(int32_t));

        if (out_shift == NULL || out_mult == NULL) {
            TEST_SKIP("out_shift/out_mult allocations failed\n");
            goto fully_connected_per_ch_cleanup;
        }

        for (int i = 0; i < out_channels; i++) {
            out_mult[i] = INT32_MAX / row_len + rand() % INT16_MAX;
            if (i < 4) {
                out_shift[i] = out_shift_val;
            } else {
                out_shift[i] = -10 + rand() % 5;
            }
        }

        /* Generate input and filter data */
        for (int i = 0; i < row_len; ++i) {
            input[i] = rand() % 256 - 128;
        }
        for (int i = 0; i < row_len * out_channels; ++i) {
            filter_data[i] = rand() % 256 - 128;
        }
        
        /* enable profiler */
        profile_c_start();

        /* C function */
        esp_nn_fully_connected_per_ch_s8_ansi(input, input_offset, row_len, filter_data, filter_offset,
                                    NULL, output_c, out_channels, out_offset, out_shift, out_mult,
                                    activation_min, activation_max);

        profile_c_end();
        profile_opt_start();

        /* Optimized function */
        esp_nn_fully_connected_per_ch_s8(input, input_offset, row_len, filter_data, filter_offset,
                                NULL, output_opt, out_channels, out_offset, out_shift, out_mult,
                                activation_min, activation_max);

        /* disable profiler */
        profile_opt_end();

        bool ret = CHECK_EQUAL(output_c, output_opt, out_channels);
        if (ret == false) {
            TEST_FAIL("[%3d] failed\n", itr);
            goto fully_connected_per_ch_cleanup;
        }
        TEST_PASS("[%3d] passed [row_len %"PRIu16", out_ch %"PRIu16", in_off %4"PRId32"]\n",
                  itr, row_len, out_channels, input_offset);

    fully_connected_per_ch_cleanup:
        if (out_shift) {
            free(out_shift);
        }
        if (out_mult) {
            free(out_mult);
        }
    }

fc_per_ch_s8_buffers_cleanup:
    if (input_orig) {
        free(input_orig);
    }
    if (filter_orig) {
        free(filter_orig);
    }
    if (out_c_orig) {
        free(out_c_orig);
    }
    if (out_opt_orig) {
        free(out_opt_orig);
    }
}

/**
 * Regression sweep for esp-nn#34: per-channel/per-tensor FC reported to give
 * memory-layout-dependent wrong results for a narrow output width (out_ch = 2)
 * at a large row_len.
 *
 * The other FC tests always 16-byte align `input` and `filter_data`, so two
 * things are never exercised for a TFLite-shaped geometry:
 *   a) the `(uintptr_t)input_data & 15` fast-path predicate in the S3
 *      dispatcher, i.e. the fallback into the s16 assembly, and
 *   b) narrow out_ch at a row_len that is a clean multiple of 16 (every filter
 *      row aligned, so the unaligned-filter QUP path is not entered either).
 *
 * This sweeps input and filter misalignment independently, and out_ch across
 * multiples and non-multiples of 8, so an alignment-dependent failure and an
 * out_ch-granularity failure can be told apart. Output buffers are guarded to
 * catch out-of-bounds writes past a 2-byte output.
 */

#define FC_ALIGN_ROW_LEN    1280    /* esp-nn#34 geometry: 1280 -> 2 */
#define FC_ALIGN_MAX_OUT_CH 16
#define FC_ALIGN_GUARD      32
#define FC_ALIGN_TRIALS     8

#if CONFIG_IDF_TARGET_ESP32S3
extern int32_t esp_nn_dot_s8_unaligned_esp32s3(const int8_t *a,
                                               const int8_t *b,
                                               int32_t len_div16);

static bool fc_check_exact_sized_dot_product(void)
{
    const int vector_counts[] = {1, 2, 39, 40};
    const int offsets[] = {0, 1, 7, 15};

    for (int vc = 0; vc < (int)(sizeof(vector_counts) / sizeof(vector_counts[0])); ++vc) {
        const int len = vector_counts[vc] * 16;
        for (int oi = 0; oi < (int)(sizeof(offsets) / sizeof(offsets[0])); ++oi) {
            const int offset = offsets[oi];
            int8_t *a = ESP_NN_TEST_ALLOC(len);
            int8_t *b_base = ESP_NN_TEST_ALLOC(len + offset);
            if (!a || !b_base) {
                free(a);
                free(b_base);
                return false;
            }
            int8_t *b = b_base + offset;
            int32_t expected = 0;
            for (int i = 0; i < len; ++i) {
                a[i] = rand() % 256 - 128;
                b[i] = rand() % 256 - 128;
                expected += (int32_t)a[i] * b[i];
            }
            int32_t actual = esp_nn_dot_s8_unaligned_esp32s3(
                    a, b, vector_counts[vc]);
            free(a);
            free(b_base);
            if (actual != expected) {
                return false;
            }
        }
    }
    return true;
}
#endif

typedef struct {
    int mismatch_pt;    /* per-tensor kernel vs its ansi reference */
    int mismatch_pc;    /* per-channel kernel vs its ansi reference */
    int guard_pt;       /* guard bytes clobbered by per-tensor kernel */
    int guard_pc;       /* guard bytes clobbered by per-channel kernel */
} fc_align_result_t;

/* Runs FC_ALIGN_TRIALS randomized trials for one (row_len, out_ch, alignment)
 * point and accumulates mismatches/guard corruption into `res`. */
static void fc_align_run_point(int8_t *input, int8_t *filter_data,
                               int8_t *out_region, int8_t *out_ref,
                               uint16_t row_len, uint16_t out_channels,
                               int32_t *out_mult, int32_t *out_shift,
                               int32_t input_offset, fc_align_result_t *res)
{
    /* Quantization params taken from the esp-nn#34 report. */
    const int32_t filter_offset = 0;    /* TFLite int8 weights are symmetric */
    const int32_t out_offset = -128;
    const int32_t activation_min = -128;
    const int32_t activation_max = 127;
    const int32_t mult = 1355715584;
    const int32_t shift = -6;

    int8_t *out = out_region + FC_ALIGN_GUARD;
    /* TFLite FULLY_CONNECTED always carries a bias; the older FC tests only
     * cover the bias == NULL case, so exercise a real one here. */
    int32_t bias[FC_ALIGN_MAX_OUT_CH];

    for (int c = 0; c < out_channels; c++) {
        out_mult[c] = mult - c * 12345;
        out_shift[c] = shift;
    }

    for (int t = 0; t < FC_ALIGN_TRIALS; t++) {
        for (int i = 0; i < row_len; ++i) {
            input[i] = rand() % 256 - 128;
        }
        for (int i = 0; i < row_len * out_channels; ++i) {
            filter_data[i] = rand() % 256 - 128;
        }
        for (int c = 0; c < out_channels; c++) {
            bias[c] = (rand() % 256 - 128) * 64;
        }

        /* ---- per-tensor kernel ---- */
        memset(out_region, 0xA5, FC_ALIGN_GUARD * 2 + out_channels);
        esp_nn_fully_connected_s8(input, input_offset, row_len, filter_data,
                                  filter_offset, bias, out, out_channels,
                                  out_offset, shift, mult,
                                  activation_min, activation_max);
        esp_nn_fully_connected_s8_ansi(input, input_offset, row_len, filter_data,
                                       filter_offset, bias, out_ref, out_channels,
                                       out_offset, shift, mult,
                                       activation_min, activation_max);
        if (!CHECK_EQUAL(out, out_ref, out_channels)) {
            res->mismatch_pt++;
        }
        for (int i = 0; i < FC_ALIGN_GUARD; i++) {
            if (out_region[i] != (int8_t) 0xA5 ||
                out_region[FC_ALIGN_GUARD + out_channels + i] != (int8_t) 0xA5) {
                res->guard_pt++;
                break;
            }
        }

        /* ---- per-channel kernel ---- */
        memset(out_region, 0xA5, FC_ALIGN_GUARD * 2 + out_channels);
        esp_nn_fully_connected_per_ch_s8(input, input_offset, row_len, filter_data,
                                         filter_offset, bias, out, out_channels,
                                         out_offset, out_shift, out_mult,
                                         activation_min, activation_max);
        esp_nn_fully_connected_per_ch_s8_ansi(input, input_offset, row_len,
                                              filter_data, filter_offset, bias,
                                              out_ref, out_channels, out_offset,
                                              out_shift, out_mult,
                                              activation_min, activation_max);
        if (!CHECK_EQUAL(out, out_ref, out_channels)) {
            res->mismatch_pc++;
        }
        for (int i = 0; i < FC_ALIGN_GUARD; i++) {
            if (out_region[i] != (int8_t) 0xA5 ||
                out_region[FC_ALIGN_GUARD + out_channels + i] != (int8_t) 0xA5) {
                res->guard_pc++;
                break;
            }
        }
    }
}

/* `what` may be NULL when the caller has already printed its own label. */
static void fc_align_report(const char *what, int value,
                            const fc_align_result_t *res)
{
    bool ok = (res->mismatch_pt == 0 && res->mismatch_pc == 0 &&
               res->guard_pt == 0 && res->guard_pc == 0);
    if (ok) {
        esp_nn_test_pass();
    } else {
        esp_nn_test_fail();
    }
    printf("%s", ok ? ANSI_COLOR_GREEN : ANSI_COLOR_RED);
    if (what) {
        printf("[%-14s %2d] ", what, value);
    }
    printf("per-tensor %d/%d, per-channel %d/%d, guard pt %d pc %d%s\n",
           res->mismatch_pt, FC_ALIGN_TRIALS, res->mismatch_pc, FC_ALIGN_TRIALS,
           res->guard_pt, res->guard_pc, ANSI_COLOR_RESET);
}

void esp_nn_fully_connected_align_s8_test()
{
    const size_t filter_bytes = (size_t) FC_ALIGN_ROW_LEN * FC_ALIGN_MAX_OUT_CH;
    int8_t *input_orig = ESP_NN_TEST_ALLOC(FC_ALIGN_ROW_LEN + 32);
    int8_t *filter_orig = ESP_NN_TEST_ALLOC(filter_bytes + 32);
    int8_t *out_region = ESP_NN_TEST_ALLOC(FC_ALIGN_GUARD * 2 + FC_ALIGN_MAX_OUT_CH);
    int8_t *out_ref = ESP_NN_TEST_ALLOC(FC_ALIGN_MAX_OUT_CH);
    int32_t *out_mult = ESP_NN_TEST_ALLOC(FC_ALIGN_MAX_OUT_CH * sizeof(int32_t));
    int32_t *out_shift = ESP_NN_TEST_ALLOC(FC_ALIGN_MAX_OUT_CH * sizeof(int32_t));

    if (!input_orig || !filter_orig || !out_region || !out_ref ||
        !out_mult || !out_shift) {
        TEST_SKIP("%s allocations failed\n", __FUNCTION__);
        goto fc_align_cleanup;
    }

    int8_t *input_base = (int8_t *)(((uintptr_t) input_orig + 15) & ~(uintptr_t) 15);
    int8_t *filter_base = (int8_t *)(((uintptr_t) filter_orig + 15) & ~(uintptr_t) 15);

    printf("\n######## Running %s ##########\n", __FUNCTION__);
    printf("geometry: row_len %d, filter_offset 0, input_offset -3 (esp-nn#34)\n",
           FC_ALIGN_ROW_LEN);

#if CONFIG_IDF_TARGET_ESP32S3
    if (fc_check_exact_sized_dot_product()) {
        TEST_PASS("-- exact-sized bounded dot-product inputs: passed\n");
    } else {
        TEST_FAIL("-- exact-sized bounded dot-product inputs: failed\n");
    }
#endif

    /* Sweep A: input misalignment 0..15, filter 16-byte aligned, out_ch = 2.
     * Exercises the `input_data & 15` dispatcher predicate. */
    printf("-- sweep A: input misalignment, out_ch 2, filter aligned --\n");
    for (int off = 0; off < 16; off++) {
        fc_align_result_t res = {0};
        fc_align_run_point(input_base + off, filter_base, out_region, out_ref,
                           FC_ALIGN_ROW_LEN, 2, out_mult, out_shift, -3, &res);
        fc_align_report("input off", off, &res);
    }

    /* Sweep B: filter misalignment 0..15, input 16-byte aligned, out_ch = 2. */
    printf("-- sweep B: filter misalignment, out_ch 2, input aligned --\n");
    for (int off = 0; off < 16; off++) {
        fc_align_result_t res = {0};
        fc_align_run_point(input_base, filter_base + off, out_region, out_ref,
                           FC_ALIGN_ROW_LEN, 2, out_mult, out_shift, -3, &res);
        fc_align_report("filter off", off, &res);
    }

    /* Sweep C: out_ch across multiples and non-multiples of 8, at both an
     * aligned and a misaligned input, to separate an out_ch-granularity
     * failure from an alignment failure. */
    const uint16_t out_chs[] = {1, 2, 3, 7, 8, 15, 16};
    for (int a = 0; a < 2; a++) {
        int off = a ? 4 : 0;
        printf("-- sweep C: out_ch sweep, input off %d --\n", off);
        for (int i = 0; i < (int)(sizeof(out_chs) / sizeof(out_chs[0])); i++) {
            fc_align_result_t res = {0};
            fc_align_run_point(input_base + off, filter_base, out_region, out_ref,
                               FC_ALIGN_ROW_LEN, out_chs[i], out_mult, out_shift,
                               -3, &res);
            fc_align_report("out_ch", out_chs[i], &res);
        }
    }

    /* Sweep D0: row_len below one SIMD width, where the header now promises
     * correctness too. Misaligned small rows go to ansi, 8-aligned ones reach
     * the s16 assembly's scalar tail. Both need covering. */
    const uint16_t small_rows[] = {1, 5, 8, 15, 16, 17};
    printf("-- sweep D0: small row_len, out_ch 2, input off 0/1/8 --\n");
    for (int i = 0; i < (int)(sizeof(small_rows) / sizeof(small_rows[0])); i++) {
        for (int j = 0; j < 3; j++) {
            const int off = (int[]){0, 1, 8}[j];
            fc_align_result_t res = {0};
            fc_align_run_point(input_base + off, filter_base, out_region, out_ref,
                               small_rows[i], 2, out_mult, out_shift, -3, &res);
            printf("  row_len %2u / in off %d: ", small_rows[i], off);
            fc_align_report(NULL, 0, &res);
        }
    }

    /* Sweep D: row_len not a multiple of 16, so filter rows are unaligned too
     * and a misaligned input cannot be rescued by swapping the operands. */
    const int align_offs[] = {0, 1, 4, 8};
    printf("-- sweep D: row_len 1271 (odd), out_ch 2, input misalignment --\n");
    for (int i = 0; i < (int)(sizeof(align_offs) / sizeof(align_offs[0])); i++) {
        fc_align_result_t res = {0};
        fc_align_run_point(input_base + align_offs[i], filter_base, out_region,
                           out_ref, 1271, 2, out_mult, out_shift, -3, &res);
        fc_align_report("input off", align_offs[i], &res);
    }

    /* Sweep E: input and filter both misaligned. */
    printf("-- sweep E: input + filter misalignment, out_ch 2 --\n");
    for (int i = 0; i < (int)(sizeof(align_offs) / sizeof(align_offs[0])); i++) {
        for (int j = 0; j < (int)(sizeof(align_offs) / sizeof(align_offs[0])); j++) {
            fc_align_result_t res = {0};
            fc_align_run_point(input_base + align_offs[i],
                               filter_base + align_offs[j], out_region, out_ref,
                               FC_ALIGN_ROW_LEN, 2, out_mult, out_shift, -3, &res);
            printf("  in off %d / filt off %d: ", align_offs[i], align_offs[j]);
            fc_align_report(NULL, 0, &res);
        }
    }

    /* Sweep F: the S3 one-pass kernel (16-byte aligned input,
     * filter_offset 0) at the edges of its input offset handling. 128 runs
     * as 127 + 1. 129 and -129 are past the API range: the kernel still
     * splits them into two s8 broadcasts. Row lengths: one vector, an odd
     * number of vectors, and two that are not whole vectors. Filter offset 4
     * makes every row unaligned. */
    const int32_t f_ins[] = {128, 127, -128, 0, 129, -129};
    const uint16_t f_rows[] = {16, 48, 33, 271};
    printf("-- sweep F: input offset 128/127/-128/0/129/-129, row_len 16/48/33/271, filter off 0/4 --\n");
    for (int i = 0; i < (int)(sizeof(f_ins) / sizeof(f_ins[0])); i++) {
        for (int j = 0; j < (int)(sizeof(f_rows) / sizeof(f_rows[0])); j++) {
            for (int k = 0; k < 2; k++) {
                fc_align_result_t res = {0};
                fc_align_run_point(input_base, filter_base + 4 * k, out_region,
                                   out_ref, f_rows[j], 3, out_mult, out_shift,
                                   f_ins[i], &res);
                printf("  in_off %4d / row_len %3u / filt off %d: ",
                       (int) f_ins[i], f_rows[j], 4 * k);
                fc_align_report(NULL, 0, &res);
            }
        }
    }

fc_align_cleanup:
    if (input_orig) {
        free(input_orig);
    }
    if (filter_orig) {
        free(filter_orig);
    }
    if (out_region) {
        free(out_region);
    }
    if (out_ref) {
        free(out_ref);
    }
    if (out_mult) {
        free(out_mult);
    }
    if (out_shift) {
        free(out_shift);
    }
}

/**
 * Large layers on both sides of the ESP32-S3 dot-product threshold (row_len
 * 256), with 16-byte aligned operands (the fast paths) and with operands at
 * 8 mod 16 (the s16 assembly). Every channel must match the reference.
 * bench_app times the same shapes.
 */
void esp_nn_fully_connected_large_s8_test()
{
    const struct { uint16_t row_len; uint16_t out_ch; int32_t io; } cases[] = {
        { 256, 256, -3 },
        { 512, 128, -3 },
        { 320, 320, -3 },
        { 128, 256, -3 },
        {  64, 256, -3 },
        { 128, 256,  0 },
        { 512, 128, 128 },
        { 200,  64, 128 },
    };
    const int32_t filter_offset = 0;    /* symmetric weights, as real int8 models */
    const int32_t out_mult = 1355715584, out_shift = -6;

    printf("\n######## Running %s ##########\n", __FUNCTION__);

    for (int c = 0; c < (int)(sizeof(cases) / sizeof(cases[0])); c++) {
        const uint16_t row_len = cases[c].row_len, out_ch = cases[c].out_ch;
        const int32_t input_offset = cases[c].io;
        /* +32 slack so the operands can be pushed off 16-byte alignment */
        int8_t *input_raw  = ESP_NN_TEST_ALLOC(row_len + 32);
        int8_t *filter_raw = ESP_NN_TEST_ALLOC((size_t)row_len * out_ch + 32);
        int8_t *out_raw    = ESP_NN_TEST_ALLOC(out_ch + 16);
        int8_t *ref        = ESP_NN_TEST_ALLOC(out_ch);
        int32_t *bias      = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        if (!input_raw || !filter_raw || !out_raw || !ref || !bias) {
            TEST_SKIP("[%3dx%3d io %d] allocation failed\n", row_len, out_ch, (int) input_offset);
            goto large_cleanup;
        }
        int8_t *out = (int8_t *)(((uintptr_t)out_raw + 15) & ~(uintptr_t)15);

        for (int i = 0; i < out_ch; i++) {
            bias[i] = (rand() % 256 - 128) * 64;
        }
        /* Offset 0 is 16-byte aligned (TFLite Micro's arena); 8 sends the
         * ESP32-S3 dispatcher to its s16 assembly. */
        for (int off = 0; off <= 8; off += 8) {
            int8_t *input  = (int8_t *)(((uintptr_t)input_raw  + 15) & ~(uintptr_t)15) + off;
            int8_t *filter = (int8_t *)(((uintptr_t)filter_raw + 15) & ~(uintptr_t)15) + off;
            for (int i = 0; i < row_len; i++) {
                input[i] = rand() % 256 - 128;
            }
            for (int i = 0; i < row_len * out_ch; i++) {
                filter[i] = rand() % 256 - 128;
            }
            esp_nn_fully_connected_s8_ansi(input, input_offset, row_len, filter, filter_offset,
                                           bias, ref, out_ch, 0, out_shift, out_mult, -128, 127);
            profile_opt_start();
            esp_nn_fully_connected_s8(input, input_offset, row_len, filter, filter_offset,
                                      bias, out, out_ch, 0, out_shift, out_mult, -128, 127);
            profile_opt_end();
            if (!CHECK_EQUAL(out, ref, out_ch)) {
                TEST_FAIL("[%3dx%3d io %d, operands at %d mod 16] failed\n",
                          row_len, out_ch, (int) input_offset, off);
            } else {
                TEST_PASS("[%3dx%3d io %d, operands at %d mod 16] passed\n",
                          row_len, out_ch, (int) input_offset, off);
            }
        }

    large_cleanup:
        free(input_raw);
        free(filter_raw);
        free(out_raw);
        free(ref);
        free(bias);
    }
}

/**
 * Dual-core fully connected against ANSI. Each shape runs at input offset 0
 * and -128, on the per-tensor and per-channel APIs. The test enables the
 * worker and, where dual-core FC is supported, fails if the worker does not
 * start or a shape cannot be allocated. A target without dual-core FC,
 * including S31, still skips a shape that does not fit. Shapes below a
 * chip's floor still have to match. 513 leaves the caller one output past
 * a multiple of 8. 530 and 200 are even, but half of each is not a multiple
 * of 8, so (outputs / 2) & ~7 moves the split.
 * Per-channel shift and multiplier are not one value for every output, so a
 * slice that drops shifts+start or mults+start cannot match.
 * The sixth shape repeats 384x512 with filter offset 5, the nonzero value
 * the small single-core sweeps use. Both cores still run.
 */
void esp_nn_fully_connected_dual_core_s8_test()
{
    const struct {
        uint16_t row_len;
        uint16_t out_ch;
        int32_t filter_offset;
    } shapes[] = {
        {24, 192, 0},
        {384, 512, 0},
        {400, 513, 0},
        {384, 530, 0},
        {33, 200, 0},
        {384, 512, 5},
    };
    const int32_t input_offsets[] = {0, -128};
    const int32_t out_offset = 0;
    const int32_t out_shift = -8;
    const int32_t out_mult = 1355715584;
    const int32_t activation_min = -128;
    const int32_t activation_max = 127;

    printf("\n######## Running %s ##########\n", __FUNCTION__);
    esp_nn_dual_core_enable();
#if ESP_NN_DUAL_CORE_SUPPORTED
    if (!esp_nn_dual_core_active()) {
        TEST_FAIL("dual-core worker did not start\n");
        return;
    }
#endif

    for (int s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++) {
        const uint16_t row_len = shapes[s].row_len;
        const uint16_t out_ch = shapes[s].out_ch;
        const int32_t filter_offset = shapes[s].filter_offset;
        int8_t *input_raw = ESP_NN_TEST_ALLOC(row_len + 32);
        int8_t *filter_raw = ESP_NN_TEST_ALLOC((size_t)row_len * out_ch + 32);
        /* 15 bytes to align out, plus 16 guard bytes after out_ch. */
        int8_t *out_raw = ESP_NN_TEST_ALLOC((size_t)out_ch + 32);
        int8_t *ref = ESP_NN_TEST_ALLOC(out_ch);
        int32_t *bias = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        int32_t *ch_shift = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        int32_t *ch_mult = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        if (!input_raw || !filter_raw || !out_raw || !ref || !bias || !ch_shift || !ch_mult) {
#if ESP_NN_DUAL_CORE_SUPPORTED
            TEST_FAIL("[%3dx%3d] allocation failed\n", row_len, out_ch);
#else
            TEST_SKIP("[%3dx%3d] allocation failed\n", row_len, out_ch);
#endif
            goto dual_cleanup;
        }

        int8_t *input = (int8_t *)(((uintptr_t)input_raw + 15) & ~(uintptr_t)15);
        int8_t *filter = (int8_t *)(((uintptr_t)filter_raw + 15) & ~(uintptr_t)15);
        int8_t *out = (int8_t *)(((uintptr_t)out_raw + 15) & ~(uintptr_t)15);
        uint32_t state = 0x9e3779b9u ^ ((uint32_t)row_len << 16) ^ out_ch ^
                         (uint32_t)filter_offset;
        for (int i = 0; i < row_len; i++) {
            state = state * 1664525u + 1013904223u;
            input[i] = (int8_t)(state >> 24);
        }
        for (size_t i = 0; i < (size_t)row_len * out_ch; i++) {
            state = state * 1664525u + 1013904223u;
            filter[i] = (int8_t)(state >> 24);
        }
        for (int i = 0; i < out_ch; i++) {
            bias[i] = (int32_t)((i % 31) - 15) * 64;
            ch_shift[i] = -12 + (i % 7);
            ch_mult[i] = 1000000000 + (int32_t)((i * 97) % 500000000);
        }

        for (int o = 0; o < (int)(sizeof(input_offsets) / sizeof(input_offsets[0])); o++) {
            const int32_t input_offset = input_offsets[o];
            esp_nn_fully_connected_s8_ansi(input, input_offset, row_len, filter, filter_offset,
                                           bias, ref, out_ch, out_offset, out_shift, out_mult,
                                           activation_min, activation_max);
            /* 0x5a makes an unwritten channel fail. The 16 bytes after out_ch catch an overrun. */
            memset(out, 0x5a, (size_t)out_ch + 16);
            profile_opt_start();
            esp_nn_fully_connected_s8(input, input_offset, row_len, filter, filter_offset,
                                      bias, out, out_ch, out_offset, out_shift, out_mult,
                                      activation_min, activation_max);
            profile_opt_end();
            bool tail_ok = true;
            for (int i = 0; i < 16; i++) {
                if (out[out_ch + i] != (int8_t)0x5a) {
                    tail_ok = false;
                    break;
                }
            }
            if (!CHECK_EQUAL(out, ref, out_ch) || !tail_ok) {
                TEST_FAIL("[%3dx%3d io %d fo %d per-tensor] failed\n",
                          row_len, out_ch, (int) input_offset, (int) filter_offset);
            } else {
                TEST_PASS("[%3dx%3d io %d fo %d per-tensor] passed\n",
                          row_len, out_ch, (int) input_offset, (int) filter_offset);
            }

            esp_nn_fully_connected_per_ch_s8_ansi(input, input_offset, row_len, filter, filter_offset,
                                                  bias, ref, out_ch, out_offset, ch_shift, ch_mult,
                                                  activation_min, activation_max);
            memset(out, 0x5a, (size_t)out_ch + 16);
            profile_opt_start();
            esp_nn_fully_connected_per_ch_s8(input, input_offset, row_len, filter, filter_offset,
                                             bias, out, out_ch, out_offset, ch_shift, ch_mult,
                                             activation_min, activation_max);
            profile_opt_end();
            tail_ok = true;
            for (int i = 0; i < 16; i++) {
                if (out[out_ch + i] != (int8_t)0x5a) {
                    tail_ok = false;
                    break;
                }
            }
            if (!CHECK_EQUAL(out, ref, out_ch) || !tail_ok) {
                TEST_FAIL("[%3dx%3d io %d fo %d per-channel] failed\n",
                          row_len, out_ch, (int) input_offset, (int) filter_offset);
            } else {
                TEST_PASS("[%3dx%3d io %d fo %d per-channel] passed\n",
                          row_len, out_ch, (int) input_offset, (int) filter_offset);
            }
        }

    dual_cleanup:
        free(input_raw);
        free(filter_raw);
        free(out_raw);
        free(ref);
        free(bias);
        free(ch_shift);
        free(ch_mult);
    }
}

/**
 * Batched dual-core fully connected against the ANSI batch kernel. The test
 * enables the worker and, where dual-core FC is supported, fails if the worker
 * does not start. A target without dual-core FC, including S31, still runs
 * every shape on one core and skips a shape that does not fit.
 * 4x64x32 is the output floor on S3 and P4, on a row the s8 dot path
 * accepts. Its input offset is 0, so both cores skip the filter-sum
 * correction. The other cases use input offset 7.
 * 4x16x48 splits on P4. S3 keeps it on one core, because a row of
 * 16 misses the dot path.
 * 4x8x32 and 4x15x48 split on P4. The row is shorter than 16, and the
 * batch is at least 4 with at least 32 outputs. 3x8x32 stays on one
 * core on P4, because batch 2 and 3 keep the row floor of 16. S3 keeps
 * all three on one core.
 * 4x64x49 is odd, so one core owns one more channel. 4x64x64 passes bias.
 * 4x64x24 is under both floors. The sixth case repeats 4x64x32 with filter
 * offset 5, the nonzero value the small single-core sweeps use. Both cores
 * call the per-row kernel. Those cases keep filter offset 0.
 * 4x40x48 splits on P4. The row is not a multiple of 16, so the worker loads
 * unaligned rows after test_app has cleared the PIE unaligned-load bit.
 * S3 keeps 4x40x48 on one core, because a row of 40 misses the dot path.
 * The aligned 4x64x32 case with input offset 7 is repeated with the input
 * one byte past alignment and the filter left aligned, so S3 passes the
 * filter to the dot first. The other cases keep both operands 16-byte
 * aligned. Per-channel shift and multiplier are not one value for every
 * output. The output is filled with 0x5a, and 16 bytes after the last
 * batch must stay 0x5a.
 */
void esp_nn_fully_connected_per_ch_s8_batch_dual_core_test()
{
    const struct {
        int batches;
        int row_len;
        int out_ch;
        int with_bias;
        int32_t filter_offset;
        int32_t input_offset;
        int in_align;
    } shapes[] = {
        {4, 64, 32, 0, 0, 0, 0},
        {4, 16, 48, 0, 0, 7, 0},
        {4, 64, 49, 0, 0, 7, 0},
        {4, 64, 64, 1, 0, 7, 0},
        {4, 64, 24, 0, 0, 7, 0},
        {4, 64, 32, 0, 5, 7, 0},
        {4, 40, 48, 0, 0, 7, 0},
        {4, 64, 32, 0, 0, 7, 1},
        {4,  8, 32, 0, 0, 7, 0},
        {4, 15, 48, 0, 0, 7, 0},
        {3,  8, 32, 0, 0, 7, 0},
    };
    const int32_t out_offset = 7;
    const int32_t activation_min = -128;
    const int32_t activation_max = 127;

    printf("\n######## Running %s ##########\n", __FUNCTION__);
    esp_nn_dual_core_enable();
#if ESP_NN_DUAL_CORE_SUPPORTED
    if (!esp_nn_dual_core_active()) {
        TEST_FAIL("dual-core worker did not start\n");
        return;
    }
#endif

    for (int s = 0; s < (int)(sizeof(shapes) / sizeof(shapes[0])); s++) {
        const int batches = shapes[s].batches;
        const int row_len = shapes[s].row_len;
        const int out_ch = shapes[s].out_ch;
        const int with_bias = shapes[s].with_bias;
        const int32_t filter_offset = shapes[s].filter_offset;
        const int32_t input_offset = shapes[s].input_offset;
        const int in_align = shapes[s].in_align;
        const int out_count = batches * out_ch;
        /* 16 bytes to align, the input shift, and the unaligned dot's over-read. */
        int8_t *input_raw = ESP_NN_TEST_ALLOC((size_t)batches * row_len + 64);
        int8_t *filter_raw = ESP_NN_TEST_ALLOC((size_t)row_len * out_ch + 32);
        /* 15 bytes to align out, plus 16 guard bytes after the last batch. */
        int8_t *out_raw = ESP_NN_TEST_ALLOC((size_t)out_count + 32);
        int8_t *ref = ESP_NN_TEST_ALLOC((size_t)out_count);
        int32_t *bias = with_bias ? ESP_NN_TEST_ALLOC((size_t)out_ch * sizeof(int32_t)) : NULL;
        int32_t *ch_shift = ESP_NN_TEST_ALLOC((size_t)out_ch * sizeof(int32_t));
        int32_t *ch_mult = ESP_NN_TEST_ALLOC((size_t)out_ch * sizeof(int32_t));
        if (!input_raw || !filter_raw || !out_raw || !ref || !ch_shift || !ch_mult ||
                (with_bias && !bias)) {
#if ESP_NN_DUAL_CORE_SUPPORTED
            TEST_FAIL("[%d x %d x %d] allocation failed\n", batches, row_len, out_ch);
#else
            TEST_SKIP("[%d x %d x %d] allocation failed\n", batches, row_len, out_ch);
#endif
            goto batch_dual_cleanup;
        }

        int8_t *input = (int8_t *)((((uintptr_t)input_raw + 15) & ~(uintptr_t)15) +
                                   (uintptr_t)in_align);
        int8_t *filter = (int8_t *)(((uintptr_t)filter_raw + 15) & ~(uintptr_t)15);
        int8_t *out = (int8_t *)(((uintptr_t)out_raw + 15) & ~(uintptr_t)15);
        uint32_t state = 0x9e3779b9u ^ ((uint32_t)row_len << 16) ^
                         ((uint32_t)out_ch << 8) ^ (uint32_t)batches ^
                         (uint32_t)filter_offset ^ ((uint32_t)in_align << 4);
        for (int i = 0; i < batches * row_len; i++) {
            state = state * 1664525u + 1013904223u;
            input[i] = (int8_t)(state >> 24);
        }
        for (int i = 0; i < row_len * out_ch; i++) {
            state = state * 1664525u + 1013904223u;
            filter[i] = (int8_t)(state >> 24);
        }
        for (int i = 0; i < out_ch; i++) {
            if (bias) {
                bias[i] = (int32_t)((i % 31) - 15) * 64;
            }
            ch_shift[i] = -12 + (i % 7);
            ch_mult[i] = 1000000000 + (int32_t)((i * 97) % 500000000);
        }

        esp_nn_fully_connected_per_ch_s8_batch_ansi(input, input_offset, row_len, filter,
                                                    filter_offset, bias, ref, out_ch, out_offset,
                                                    ch_shift, ch_mult, activation_min,
                                                    activation_max, batches);
        /* 0x5a makes an unwritten channel fail. The 16 bytes after the last batch catch an overrun. */
        memset(out, 0x5a, (size_t)out_count + 16);
        profile_opt_start();
        esp_nn_fully_connected_per_ch_s8_batch(input, input_offset, row_len, filter, filter_offset,
                                               bias, out, out_ch, out_offset, ch_shift, ch_mult,
                                               activation_min, activation_max, batches);
        profile_opt_end();
        bool tail_ok = true;
        for (int i = 0; i < 16; i++) {
            if (out[out_count + i] != (int8_t)0x5a) {
                tail_ok = false;
                break;
            }
        }
        if (!CHECK_EQUAL(out, ref, out_count) || !tail_ok) {
            TEST_FAIL("[%d x %d x %d bias %d io %d fo %d ia %d] failed\n",
                      batches, row_len, out_ch, with_bias, (int) input_offset,
                      (int) filter_offset, in_align);
        } else {
            TEST_PASS("[%d x %d x %d bias %d io %d fo %d ia %d] passed\n",
                      batches, row_len, out_ch, with_bias, (int) input_offset,
                      (int) filter_offset, in_align);
        }

    batch_dual_cleanup:
        free(input_raw);
        free(filter_raw);
        free(out_raw);
        free(ref);
        free(bias);
        free(ch_shift);
        free(ch_mult);
    }
}

void esp_nn_fully_connected_per_ch_s8_batch_test()
{
    printf("\n######## Running %s ##########\n", __FUNCTION__);
    /* (batches, row_len, out_ch, input_offset, input misalign, filter misalign,
     * filter_offset, with_bias).
     * row_len a multiple of 16 keeps the s8 fast path. On S3, 33 runs the
     * one-pass kernel once per batch row, and its rows start at differing
     * offsets, so it covers unaligned filter rows. in_off 0 skips the
     * correction. On P4 and S31, a row shorter
     * than 16 with more than one batch and filter offset 0 stays in the batch
     * scalar loop, except on dual-core P4 from a batch of 4 with at least
     * 32 outputs and a row of 8 to 15, which splits. A single batch calls
     * the per-row kernel once. A nonzero
     * filter offset that the split declines calls the per-row kernel once
     * per batch. When the split takes it, each core calls that kernel on
     * its own channels. with_bias passes one bias array to the
     * batch call and to the ANSI reference. On S3, the weight-stationary
     * loop is only eligible when the fast
     * path is, so a misaligned input (or filter) or a short row stays off
     * that loop. On P4 and S31 the batch kernel stays in place for a
     * misaligned input or filter. Batched output must match the per-row
     * ANSI reference. */
    const struct {
        int batches, row_len, out_ch;
        int32_t in_off;
        int in_align, f_align;
        int32_t filt_off;
        int with_bias;
    } cfg[] = {
        { 48, 160, 32,  5, 0,  0, 0, 0 },   /* conformer FFN-d1 shape */
        { 48,  64, 16,  0, 0,  0, 0, 0 },   /* input_offset 0 */
        {  8,  80,  8, -3, 0,  0, 0, 0 },
        {  4,  33,  5,  7, 0,  0, 0, 0 },   /* non-multiple-of-16 row_len: S3 per-row one-pass kernel, unaligned rows */
        {  1, 128, 12, 11, 0,  0, 0, 0 },   /* single row */
        {  1, 256, 16, 128, 0,  0, 0, 0 }, /* single row: per-row one-pass path */
        {  4,  64,  8,  5, 8,  4, 0, 0 },   /* neither operand 16-aligned: per-row s16 fallback */
        {  4,  64,  8, -3, 4,  4, 0, 0 },   /* input 4-mod-8: per-row ANSI fallback */
        {  4,  64,  8,  5, 0,  4, 0, 0 },   /* fast path, unaligned filter rows */
        {  4,  64,  8, -3, 8,  0, 0, 0 },   /* fast path, filter supplied as aligned operand */
        {  4,  64, 128,  5, 8, 12, 0, 0 },  /* wide out_ch + both misaligned (fallback) */
        {  4,  64, 128,  5, 0,  0, 0, 0 },  /* wide out_ch fast path: the VLA shape */
        {  4,   7,  8,  5, 0,  0, 0, 1 },   /* row_len < 16 scalar loop, with bias */
        {  4,  64,  8,  5, 0,  0, 0, 1 },   /* fast-path bias add */
        {  4,  64,  8,  5, 0,  0, 7, 1 },   /* nonzero filter offset; same bias as ANSI */
    };
    const int n_cfg = (int)(sizeof(cfg) / sizeof(cfg[0]));
    const int32_t activation_min = -128, activation_max = 127;
    const int32_t out_offset = 7;

    for (int c = 0; c < n_cfg; c++) {
        const int B = cfg[c].batches, row_len = cfg[c].row_len, out_ch = cfg[c].out_ch;
        const int32_t input_offset = cfg[c].in_off;
        const int32_t filter_offset = cfg[c].filt_off;
        const int in_align = cfg[c].in_align;
        const int f_align  = cfg[c].f_align;

        int8_t  *in_o  = ESP_NN_TEST_ALLOC(B * row_len + 32);          /* + align/misalign */
        int8_t  *flt_o = ESP_NN_TEST_ALLOC(row_len * out_ch + 32);
        int8_t  *ob_o  = ESP_NN_TEST_ALLOC(B * out_ch + 16);
        int8_t  *or_o  = ESP_NN_TEST_ALLOC(B * out_ch + 16);
        int32_t *out_mult  = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        int32_t *out_shift = ESP_NN_TEST_ALLOC(out_ch * sizeof(int32_t));
        int32_t *bias = NULL;
        if (cfg[c].with_bias) {
            bias = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        }
        if (!in_o || !flt_o || !ob_o || !or_o || !out_mult || !out_shift ||
                (cfg[c].with_bias && !bias)) {
            TEST_SKIP("%s alloc failed\n", __FUNCTION__);
            goto fc_batch_cleanup;
        }
        int8_t *input       = (int8_t *)((((uintptr_t)in_o  + 15) & ~(uintptr_t)15) + in_align);
        int8_t *filter      = (int8_t *)((((uintptr_t)flt_o + 15) & ~(uintptr_t)15) + f_align);
        int8_t *out_batched = (int8_t *)(((uintptr_t)ob_o  + 15) & ~(uintptr_t)15);
        int8_t *out_ref     = (int8_t *)(((uintptr_t)or_o  + 15) & ~(uintptr_t)15);

        for (int i = 0; i < out_ch; i++) {
            out_mult[i]  = INT32_MAX / row_len + rand() % INT16_MAX;
            out_shift[i] = -10 + rand() % 5;
            if (bias) {
                bias[i] = (rand() % 256 - 128) * 64;
            }
        }
        for (int i = 0; i < B * row_len; i++)     input[i]  = rand() % 256 - 128;
        for (int i = 0; i < row_len * out_ch; i++) filter[i] = rand() % 256 - 128;

        /* batched: one weight-stationary pass over all rows */
        esp_nn_fully_connected_per_ch_s8_batch(input, input_offset, row_len, filter,
                filter_offset, bias, out_batched, out_ch, out_offset, out_shift,
                out_mult, activation_min, activation_max, B);

        /* reference: the per-row kernel, once per row */
        for (int b = 0; b < B; b++) {
            esp_nn_fully_connected_per_ch_s8_ansi(input + b * row_len, input_offset,
                    row_len, filter, filter_offset, bias, out_ref + b * out_ch, out_ch,
                    out_offset, out_shift, out_mult, activation_min, activation_max);
        }

        if (CHECK_EQUAL(out_ref, out_batched, B * out_ch) == false) {
            TEST_FAIL("[%3d] failed [B %d, row_len %d, out_ch %d, filt_off %"PRId32", bias %d, in_align %d, f_align %d]\n",
                   c, B, row_len, out_ch, filter_offset, bias != NULL, in_align, f_align);
        } else {
            TEST_PASS("[%3d] passed [B %d, row_len %d, out_ch %d, in_off %"PRId32", filt_off %"PRId32", bias %d, in_align %d, f_align %d]\n",
                   c, B, row_len, out_ch, input_offset, filter_offset, bias != NULL, in_align, f_align);
        }
    fc_batch_cleanup:
        free(in_o); free(flt_o); free(ob_o); free(or_o); free(out_mult); free(out_shift);
        free(bias);
    }
}

/* The scratch batch call takes the 1x1 path exactly when
 * esp_nn_fc_per_ch_s8_batch_via_conv() returns 1. That function exists
 * only on S3, P4 and S31. */
#if defined(CONFIG_NN_OPTIMIZED) && (defined(CONFIG_IDF_TARGET_ESP32S3) || \
        defined(CONFIG_IDF_TARGET_ESP32P4) || defined(CONFIG_IDF_TARGET_ESP32S31))
#define FC_1X1_VIA_CONV(...) esp_nn_fc_per_ch_s8_batch_via_conv(__VA_ARGS__)
#else
/* Other targets have no 1x1 path. A function, not a macro returning 0, so
 * the arguments still count as used. */
static int fc_1x1_no_conv(const int8_t *input, int32_t input_offset,
                          uint16_t row_len, const int8_t *filter,
                          int32_t filter_offset, const int32_t *bias,
                          int8_t *out, uint16_t out_ch, int32_t out_offset,
                          const int32_t *out_shift, const int32_t *out_mult,
                          int32_t act_min, int32_t act_max, int32_t batches,
                          void *scratch, size_t scratch_size)
{
    return 0;
}
#define FC_1X1_VIA_CONV(...) fc_1x1_no_conv(__VA_ARGS__)
#endif

/* A weight zero-point of 0 is the same product as a 1x1 convolution.
 * expect_s3 and expect_p4 are that path with one core. expect_s3_dual and
 * expect_p4_dual are that path after esp_nn_dual_core_enable().
 * expect_other is every remaining target. Optimized ESP32-P4 and
 * ESP32-S31 both use the P4 columns. 1 means the 1x1 convolution. The
 * numbers are written on the row. On S3, a batch of 1 or 2 whose row
 * length is not a multiple of 8 stays on fully connected even when the
 * worker is active. On P4 and S31 a row shorter than 8 or fewer than 4
 * outputs stay on fully connected. A batch of 16 or more takes the 1x1
 * when otherwise eligible, with the worker on or off. Scratch
 * mode is 0 none,
 * 1 a scratch argument of the required size, 2 one byte short, 3 only the
 * convolution setter, which the scratch batch call does not read. */
static void fc_1x1_arm(int scratch_mode, void *scratch, int scratch_bytes,
                       void **arg, size_t *arg_size)
{
    *arg = NULL;
    *arg_size = 0;
    if (scratch_mode == 1) {
        *arg = scratch;
        *arg_size = (size_t) scratch_bytes;
    } else if (scratch_mode == 2) {
        *arg = scratch;
        *arg_size = (size_t) scratch_bytes - 1;
    } else if (scratch_mode == 3) {
        esp_nn_set_conv_scratch_buf(scratch);
    } else {
        esp_nn_set_conv_scratch_buf(NULL);
    }
}

void esp_nn_fully_connected_per_ch_s8_batch_1x1_test(void)
{
    printf("\n######## Running %s ##########\n", __FUNCTION__);
    static const struct {
        const char *name;
        int batches, row_len, out_ch;
        int32_t in_off, filt_off;
        int misalign_input;
        int misalign_filter;
        int scratch_mode;
        int with_bias;
        int clamp;
        int expect_s3;
        int expect_s3_dual;
        int expect_p4;
        int expect_p4_dual;
        int expect_other;
    } cfg[] = {
        { "m16_k64_n64",       16,  64,  64, 128, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1 },
        { "m32_k64_n128",      32,  64, 128, 128, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1 },
        { "m4_k128_n192",       4, 128, 192, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1 },
        { "m4_k128_n200",       4, 128, 200, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1 },
        { "short_m15_k15_n63", 15,  15,  63, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "short_m4_k8_n32",    4,   8,  32, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "short_m3_k15_n63",   3,  15,  63, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "m16_k128_n200",     16, 128, 200, 128, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1 },
        { "m64_k128_n256",     64, 128, 256, 128, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1 },
        { "m48_k160_n32",      48, 160,  32,   5, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1 },
        { "filt7_m16_k64_n64", 16,  64,  64, 128, 7, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "misalign_m16_k64_n64", 16, 64, 64, 128, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "noscratch_m16_k64_n64", 16, 64, 64, 128, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 },
        { "tiny_m2_k32_n32",    2,  32,  32, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "edge_m3_k8_n8",      3,   8,   8, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "odd_m3_k40_n8",      3,  40,   8, 128, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "odd_m16_k40_n8",    16,  40,   8, 128, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0 },
        { "out4_m4_k64_n4",     4,  64,   4, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "m1_k8_n4",           1,   8,   4, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "odd_m1_k40_n4",      1,  40,   4,   5, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "dual_m1_k128_n256",  1, 128, 256, 128, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0 },
        { "dual_m2_k256_n128",  2, 256, 128, 128, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0 },
        { "oddrow_m1_k41_n640", 1,  41, 640, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "nodual_m2_k128_n32", 2, 128,  32, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "below_m4_k7_n16",    4,   7,  16, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "s3out_m4_k16_n7",    4,  16,   7, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "nobias_m4_k64_n16",  4,  64,  16, 128, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1 },
        { "nobias_m16_k64_n16", 16,  64,  16, 128, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1 },
        { "clamp_m4_k16_n16",   4,  16,  16, 128, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0 },
        { "clamp_m16_k16_n16", 16,  16,  16, 128, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0 },
        { "short_m16_k64_n64", 16,  64,  64, 128, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0 },
        { "unsized_m16_k64_n64", 16, 64, 64, 128, 0, 0, 0, 3, 1, 0, 0, 0, 0, 0, 0 },
        { "misfilt_m16_k64_n64", 16, 64, 64, 128, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "zero_in_m4_k8_n8",   4,   8,   8,   0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "zero_in_m16_k8_n8", 16,   8,   8,   0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0 },
        { "inoff_m3_k9_n8",     3,   9,   8,   5, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 },
        { "inoff_m16_k9_n8",   16,   9,   8,   5, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0 },
        { "m16_k4_n8",         16,   4,   8, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
        { "m32_k7_n16",        32,   7,  16, 128, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
    };
    const int n_cfg = (int) (sizeof(cfg) / sizeof(cfg[0]));
    const int32_t out_offset = 5;
    const int dual = esp_nn_dual_core_active() ? 1 : 0;

    for (int c = 0; c < n_cfg; c++) {
        const int B = cfg[c].batches;
        const int row_len = cfg[c].row_len;
        const int out_ch = cfg[c].out_ch;
        const int prefix = cfg[c].misalign_input ? 1 : 0;
        const int filt_prefix = cfg[c].misalign_filter ? 1 : 0;
        const int32_t activation_min = cfg[c].clamp ? -20 : -128;
        const int32_t activation_max = cfg[c].clamp ? 20 : 127;
#if defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S3)
        const int expect = dual ? cfg[c].expect_s3_dual : cfg[c].expect_s3;
#elif defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32P4)
        const int expect = dual ? cfg[c].expect_p4_dual : cfg[c].expect_p4;
#elif defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S31)
        const int expect = dual ? cfg[c].expect_p4_dual : cfg[c].expect_p4;
#else
        const int expect = cfg[c].expect_other;
#endif
        uint32_t seed = 2166136261u;
        const char *np = cfg[c].name;
        while (*np) {
            seed ^= (uint8_t) *np++;
            seed *= 16777619u;
        }

        int8_t *in_o = NULL, *flt_o = NULL, *ob_o = NULL, *or_o = NULL;
        int32_t *out_mult = NULL, *out_shift = NULL, *bias = NULL;
        void *scratch_raw = NULL;
        void *scratch = NULL;
        int scratch_bytes = 0;
        int8_t *input = NULL, *filter = NULL, *out_batched = NULL, *out_ref = NULL;

        in_o = ESP_NN_TEST_ALLOC((size_t) B * row_len + 32 + prefix);
        flt_o = ESP_NN_TEST_ALLOC((size_t) row_len * out_ch + 32 + filt_prefix);
        ob_o = ESP_NN_TEST_ALLOC((size_t) B * out_ch + 32);
        or_o = ESP_NN_TEST_ALLOC((size_t) B * out_ch + 32);
        out_mult = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        out_shift = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        if (cfg[c].with_bias) {
            bias = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        }
        if (!in_o || !flt_o || !ob_o || !or_o || !out_mult || !out_shift ||
                (cfg[c].with_bias && !bias)) {
            TEST_SKIP("[%s] alloc failed\n", cfg[c].name);
            goto case_cleanup;
        }
        input = (int8_t *) (((uintptr_t) in_o + 15) & ~(uintptr_t) 15);
        input += prefix;
        filter = (int8_t *) (((uintptr_t) flt_o + 15) & ~(uintptr_t) 15);
        filter += filt_prefix;
        out_batched = (int8_t *) (((uintptr_t) ob_o + 15) & ~(uintptr_t) 15);
        out_ref = (int8_t *) (((uintptr_t) or_o + 15) & ~(uintptr_t) 15);

        for (int i = 0; i < B * row_len; i++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            input[i] = (int8_t) ((int) (seed % 256) - 128);
        }
        for (int i = 0; i < row_len * out_ch; i++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            filter[i] = (int8_t) ((int) (seed % 256) - 128);
        }
        for (int i = 0; i < out_ch; i++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            out_mult[i] = INT32_MAX / row_len + (int32_t) (seed % 1000);
            out_shift[i] = -8;
            if (bias) {
                bias[i] = (int32_t) (seed % 21) - 10;
            }
        }

#if defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S3)
        esp_nn_set_conv_preferred_scratch_buf_esp32s3(NULL, 0);
#endif
        if (cfg[c].scratch_mode != 0) {
            /* The size a caller gets for this layer, before the call. */
            scratch_bytes = esp_nn_get_fc_batch_scratch_size(B, row_len, out_ch);
#if defined(ESP_NN_FC_BATCH_VIA_CONV)
            if (expect && scratch_bytes <= 0) {
                TEST_FAIL("[%s] takes the 1x1 but its size is %d\n",
                          cfg[c].name, scratch_bytes);
                goto case_cleanup;
            }
#endif
            if (scratch_bytes <= 0) {
                /* No size for this shape: pass a conv-sized buffer, so only
                 * the shape gate can decline the 1x1. */
                data_dims_t in_dims = { .width = 1, .height = B, .channels = row_len };
                data_dims_t filt_dims = { .width = 1, .height = 1, .channels = row_len };
                data_dims_t out_dims = { .width = 1, .height = B, .channels = out_ch };
                conv_params_t conv_params = {
                    .in_offset = cfg[c].in_off,
                    .out_offset = out_offset,
                    .stride = { .width = 1, .height = 1 },
                    .padding = { .width = 0, .height = 0 },
                    .dilation = { .width = 1, .height = 1 },
                    .activation = { .min = activation_min, .max = activation_max },
                };
                scratch_bytes = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims,
                                                             &out_dims, &conv_params);
            }
            if (scratch_bytes < 0) {
                scratch_bytes = 0;
            }
            if (cfg[c].scratch_mode == 2 && scratch_bytes <= 0) {
                /* Targets without the 1x1 path report no workspace, so there
                 * is no short buffer to check. A nonzero size still runs. */
                TEST_SKIP("[%s] scratch size is 0\n", cfg[c].name);
                goto case_cleanup;
            }
#if IDF_HEAP_CAPS
            scratch_raw = heap_caps_malloc((size_t) scratch_bytes + 32,
                                           MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#endif
            if (!scratch_raw) {
                scratch_raw = ESP_NN_TEST_ALLOC((size_t) scratch_bytes + 32);
            }
            if (!scratch_raw) {
                TEST_SKIP("[%s] scratch alloc failed\n", cfg[c].name);
                goto case_cleanup;
            }
            scratch = (void *) (((uintptr_t) scratch_raw + 15) & ~(uintptr_t) 15);
        }

        for (int b = 0; b < B; b++) {
            esp_nn_fully_connected_per_ch_s8_ansi(
                    input + b * row_len, cfg[c].in_off, row_len, filter,
                    cfg[c].filt_off, bias, out_ref + b * out_ch, out_ch,
                    out_offset, out_shift, out_mult, activation_min, activation_max);
        }

        void *arg = NULL;
        size_t arg_size = 0;
        fc_1x1_arm(cfg[c].scratch_mode, scratch, scratch_bytes, &arg, &arg_size);
        profile_opt_start();
        esp_nn_fully_connected_per_ch_s8_batch_scratch(
                input, cfg[c].in_off, row_len, filter, cfg[c].filt_off, bias,
                out_batched, out_ch, out_offset, out_shift, out_mult,
                activation_min, activation_max, B, arg, arg_size);
        profile_opt_end();

        int mismatch = 0;
        const int n_out = B * out_ch;
        for (int i = 0; i < n_out; i++) {
            if (out_ref[i] != out_batched[i]) {
                mismatch++;
            }
        }

        /* The outputs match on either path. Ask the same function the scratch
         * call uses. On S3, P4, and S31 that return has to match expect, so a
         * missed 1x1 dispatch fails. Other builds have no 1x1 path. */
        const int took = FC_1X1_VIA_CONV(
                input, cfg[c].in_off, row_len, filter, cfg[c].filt_off, bias,
                out_batched, out_ch, out_offset, out_shift, out_mult,
                activation_min, activation_max, B, arg, arg_size);
#if defined(CONFIG_NN_OPTIMIZED) && \
        (defined(CONFIG_IDF_TARGET_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32P4) || \
         defined(CONFIG_IDF_TARGET_ESP32S31))
        const int path_fail = (took != expect);
#else
        const int path_fail = (took != 0);
#endif
        printf("FC_BATCH_1X1 name=%s mismatch=%d expect=%d path=%d dual=%d\n",
               cfg[c].name, mismatch, expect, took, dual);
        if (mismatch != 0) {
            TEST_FAIL("[%s] failed, %d of %d outputs differ\n",
                      cfg[c].name, mismatch, n_out);
        } else if (path_fail) {
            TEST_FAIL("[%s] path=%d expect=%d\n", cfg[c].name, took, expect);
        } else {
            TEST_PASS("[%s] passed\n", cfg[c].name);
        }

    case_cleanup:
        esp_nn_set_conv_scratch_buf(NULL);
        free(in_o);
        free(flt_o);
        free(ob_o);
        free(or_o);
        free(out_mult);
        free(out_shift);
        free(bias);
        free(scratch_raw);
    }

    /* Conv height is uint16_t. A batch of 65536 must stay off the 1x1 path.
     * The buffers are 16 rows; the oversized count is only an argument. */
    {
        const int row = 64;
        const int out_ch = 64;
        const int batch_ok = 16;
        const int32_t batches_hi = (int32_t) UINT16_MAX + 1;
        int8_t *in_o = NULL, *flt_o = NULL, *out_o = NULL;
        int32_t *mult = NULL, *shift = NULL;
        void *scratch_raw = NULL;

        in_o = ESP_NN_TEST_ALLOC((size_t) batch_ok * row + 32);
        flt_o = ESP_NN_TEST_ALLOC((size_t) row * out_ch + 32);
        out_o = ESP_NN_TEST_ALLOC((size_t) batch_ok * out_ch + 32);
        mult = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        shift = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        if (!in_o || !flt_o || !out_o || !mult || !shift) {
            TEST_SKIP("[batches_above_u16] alloc failed\n");
        } else {
            int8_t *input = (int8_t *) (((uintptr_t) in_o + 15) & ~(uintptr_t) 15);
            int8_t *filter = (int8_t *) (((uintptr_t) flt_o + 15) & ~(uintptr_t) 15);
            int8_t *out = (int8_t *) (((uintptr_t) out_o + 15) & ~(uintptr_t) 15);
            data_dims_t in_dims = { .width = 1, .height = batch_ok, .channels = row };
            data_dims_t filt_dims = { .width = 1, .height = 1, .channels = row };
            data_dims_t out_dims = { .width = 1, .height = batch_ok, .channels = out_ch };
            conv_params_t conv_params = {
                .in_offset = 128, .out_offset = 5,
                .stride = { .width = 1, .height = 1 },
                .padding = { .width = 0, .height = 0 },
                .dilation = { .width = 1, .height = 1 },
                .activation = { .min = -128, .max = 127 },
            };
            int scratch_bytes;
            void *scratch = NULL;
            int took_hi;

            memset(input, 0, (size_t) batch_ok * row);
            memset(filter, 0, (size_t) row * out_ch);
            for (int i = 0; i < out_ch; i++) {
                mult[i] = INT32_MAX / row;
                shift[i] = -8;
            }
            scratch_bytes = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims,
                                                         &out_dims, &conv_params);
            if (scratch_bytes < 0) {
                scratch_bytes = 0;
            }
            if (scratch_bytes > 0) {
                scratch_raw = ESP_NN_TEST_ALLOC((size_t) scratch_bytes + 32);
            }
            if (scratch_bytes > 0 && !scratch_raw) {
                TEST_SKIP("[batches_above_u16] scratch alloc failed\n");
            } else {
                if (scratch_raw) {
                    scratch = (void *) (((uintptr_t) scratch_raw + 15) & ~(uintptr_t) 15);
                }
                took_hi = FC_1X1_VIA_CONV(
                        input, 128, row, filter, 0, NULL, out, out_ch, 5,
                        shift, mult, -128, 127, batches_hi,
                        scratch, (size_t) scratch_bytes);
                if (took_hi != 0) {
                    TEST_FAIL("[batches_above_u16] entered the 1x1 path\n");
                } else {
                    TEST_PASS("[batches_above_u16] stayed on fully connected\n");
                }
#if defined(CONFIG_NN_OPTIMIZED) && \
                (defined(CONFIG_IDF_TARGET_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32P4) || \
                 defined(CONFIG_IDF_TARGET_ESP32S31))
                {
                    int took_ok = esp_nn_fc_per_ch_s8_batch_via_conv(
                            input, 128, row, filter, 0, NULL, out, out_ch, 5,
                            shift, mult, -128, 127, batch_ok,
                            scratch, (size_t) scratch_bytes);
                    if (took_ok != 1) {
                        TEST_FAIL("[batches_u16_ok] did not enter the 1x1 path\n");
                    } else {
                        TEST_PASS("[batches_u16_ok] entered the 1x1 path\n");
                    }
                }
#endif
            }
        }
        esp_nn_set_conv_scratch_buf(NULL);
        free(in_o);
        free(flt_o);
        free(out_o);
        free(mult);
        free(shift);
        free(scratch_raw);
    }

#if defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S3)
    /* S3: an output that is not 8-byte aligned stays on fully connected.
     * With a preferred conv buffer registered, the 1x1 path stages its
     * panels there and still matches the per-row reference. */
    {
        const int batch = 16;
        const int row = 128;
        const int out_ch = 256;
        /* The panel work area: 24 * in_ch + 16 * out_ch + 16 KB + 64. */
        const size_t pref_size = 24 * row + 16 * out_ch + 16 * 1024 + 64;
        int8_t *in_o = ESP_NN_TEST_ALLOC((size_t) batch * row + 32);
        int8_t *flt_o = ESP_NN_TEST_ALLOC((size_t) row * out_ch + 32);
        int8_t *out_o = ESP_NN_TEST_ALLOC((size_t) batch * out_ch + 32);
        int8_t *ref = ESP_NN_TEST_ALLOC((size_t) batch * out_ch);
        int32_t *mult = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        int32_t *shift = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        int32_t *bias = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
        void *pref_raw = ESP_NN_TEST_ALLOC(pref_size + 32);
        int scratch_bytes = esp_nn_get_fc_batch_scratch_size(batch, row, out_ch);
        void *scratch_raw = scratch_bytes > 0 ?
                ESP_NN_TEST_ALLOC((size_t) scratch_bytes + 32) : NULL;
        if (!in_o || !flt_o || !out_o || !ref || !mult || !shift || !bias ||
                !pref_raw || !scratch_raw) {
            TEST_SKIP("[s3_out_align_preferred] alloc failed\n");
        } else {
            int8_t *input = (int8_t *) (((uintptr_t) in_o + 15) & ~(uintptr_t) 15);
            int8_t *filter = (int8_t *) (((uintptr_t) flt_o + 15) & ~(uintptr_t) 15);
            int8_t *out = (int8_t *) (((uintptr_t) out_o + 15) & ~(uintptr_t) 15);
            void *scratch = (void *) (((uintptr_t) scratch_raw + 15) & ~(uintptr_t) 15);
            void *pref = (void *) (((uintptr_t) pref_raw + 15) & ~(uintptr_t) 15);
            for (int i = 0; i < batch * row; i++) {
                input[i] = (int8_t) (rand() & 0xff);
            }
            for (int i = 0; i < row * out_ch; i++) {
                filter[i] = (int8_t) (rand() & 0xff);
            }
            for (int i = 0; i < out_ch; i++) {
                mult[i] = 0x40000000 + (rand() & 0xfffff);
                shift[i] = -8;
                bias[i] = (rand() & 0x3ff) - 512;
            }
            for (int b = 0; b < batch; b++) {
                esp_nn_fully_connected_per_ch_s8_ansi(input + b * row, 3, row,
                        filter, 0, bias, ref + b * out_ch, out_ch, -2,
                        shift, mult, -128, 127);
            }

            int took = esp_nn_fc_per_ch_s8_batch_via_conv(input, 3, row,
                    filter, 0, bias, out + 4, out_ch, -2, shift, mult,
                    -128, 127, batch, scratch, (size_t) scratch_bytes);
            if (took != 0) {
                TEST_FAIL("[s3_out_misaligned] entered the 1x1 path\n");
            } else {
                TEST_PASS("[s3_out_misaligned] stayed on fully connected\n");
            }

            memset(pref, 0x5a, pref_size);
            esp_nn_set_conv_preferred_scratch_buf_esp32s3(pref, pref_size);
            took = esp_nn_fc_per_ch_s8_batch_via_conv(input, 3, row, filter, 0,
                    bias, out, out_ch, -2, shift, mult, -128, 127, batch,
                    scratch, (size_t) scratch_bytes);
            esp_nn_set_conv_preferred_scratch_buf_esp32s3(NULL, 0);
            int mismatch = 0;
            for (int i = 0; i < batch * out_ch; i++) {
                mismatch += out[i] != ref[i];
            }
            bool pref_used = false;
            for (size_t i = 0; i < pref_size && !pref_used; i++) {
                pref_used = ((uint8_t *) pref)[i] != 0x5a;
            }
            if (took != 1 || mismatch != 0 || !pref_used) {
                TEST_FAIL("[s3_fc_preferred] took=%d mismatch=%d pref_used=%d\n",
                          took, mismatch, pref_used);
            } else {
                TEST_PASS("[s3_fc_preferred] passed\n");
            }
        }
        free(in_o);
        free(flt_o);
        free(out_o);
        free(ref);
        free(mult);
        free(shift);
        free(bias);
        free(pref_raw);
        free(scratch_raw);
    }
#endif

    /* The getter must match the 1x1 conv scratch size. Offsets are not part
     * of that size. ANSI and the generic targets report 0. */
    {
        const int32_t batches = 16;
        const uint16_t row = 64;
        const uint16_t out_ch = 64;
        data_dims_t in_dims = { .width = 1, .height = batches, .channels = row };
        data_dims_t filt_dims = { .width = 1, .height = 1, .channels = row };
        data_dims_t out_dims = { .width = 1, .height = batches, .channels = out_ch };
        conv_params_t conv_params = {
            .in_offset = 0, .out_offset = 0,
            .stride = { .width = 1, .height = 1 },
            .padding = { .width = 0, .height = 0 },
            .dilation = { .width = 1, .height = 1 },
            .activation = { .min = -128, .max = 127 },
        };
        const int got = esp_nn_get_fc_batch_scratch_size(batches, row, out_ch);
        const int ref = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims,
                                                     &out_dims, &conv_params);
        conv_params.in_offset = 128;
        conv_params.out_offset = 5;
        const int ref_off = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims,
                                                         &out_dims, &conv_params);
        in_dims.height = 3;
        in_dims.channels = 9;
        filt_dims.channels = 9;
        out_dims.height = 3;
        out_dims.channels = 8;
        conv_params.in_offset = 0;
        conv_params.out_offset = 0;
        const int odd = esp_nn_get_fc_batch_scratch_size(3, 9, 8);
        const int odd_ref = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims,
                                                         &out_dims, &conv_params);
        const int hi = esp_nn_get_fc_batch_scratch_size((int32_t) UINT16_MAX + 1,
                                                        row, out_ch);
        const int zero_batch = esp_nn_get_fc_batch_scratch_size(0, row, out_ch);
        const int neg_batch = esp_nn_get_fc_batch_scratch_size(-1, row, out_ch);
        const int zero_row = esp_nn_get_fc_batch_scratch_size(batches, 0, out_ch);
        /* Below the chip's 1x1 floor, with the worker on or off: no
         * scratch. S3: batch 2 with a 4 KB filter. P4/S31: batch 3. */
        const int below = esp_nn_get_fc_batch_scratch_size(2, 64, 64);
        const int below_pie = esp_nn_get_fc_batch_scratch_size(3, 128, 128);
#if defined(ESP_NN_FC_BATCH_VIA_CONV) && \
        (defined(CONFIG_IDF_TARGET_ESP32P4) || defined(CONFIG_IDF_TARGET_ESP32S31))
        /* Batch 3 is below the P4/S31 floor of 16. */
        const int want = ref, want_off = ref_off, want_odd = 0;
        (void) odd_ref;
        const int want_below_pie = 0;
#elif defined(ESP_NN_FC_BATCH_VIA_CONV)
        const int want = ref, want_off = ref_off, want_odd = odd_ref;
        const int want_below_pie = below_pie;
#else
        /* No 1x1 path, for example ESP32: the getter returns 0 even where
         * the conv getter does not. */
        const int want = 0, want_off = 0, want_odd = 0;
        const int want_below_pie = 0;
        (void) ref_off;
        (void) odd_ref;
#endif
        if (ESP_NN_HAS_FC_S8_BATCH_SCRATCH != 1 || got != want || want != want_off ||
                odd != want_odd || hi != 0 || zero_batch != 0 ||
                neg_batch != 0 || zero_row != 0 || below != 0 ||
                below_pie != want_below_pie) {
            TEST_FAIL("[fc_scratch_size] got=%d ref=%d odd=%d hi=%d below=%d "
                      "below_pie=%d\n", got, ref, odd, hi, below, below_pie);
#if defined(CONFIG_NN_OPTIMIZED) && \
        (defined(CONFIG_IDF_TARGET_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32P4) || \
         defined(CONFIG_IDF_TARGET_ESP32S31))
        } else if (got <= 0) {
            TEST_FAIL("[fc_scratch_size] expected a workspace, got=%d\n", got);
#endif
#if defined(CONFIG_NN_OPTIMIZED) && defined(CONFIG_IDF_TARGET_ESP32S3)
        } else if (odd <= 0 || below_pie <= 0) {
            TEST_FAIL("[fc_scratch_size] expected a workspace, odd=%d "
                      "below_pie=%d\n", odd, below_pie);
#endif
        } else {
            TEST_PASS("[fc_scratch_size] got=%d odd=%d\n", got, odd);
        }
    }

    /* A layer is sized before the worker starts. On S3, a shape that takes
     * the 1x1 only with the worker gets its scratch while the worker is off,
     * and that size runs the 1x1 once the worker is on. P4 has no such
     * shape: a short row from a batch of 4 splits on fully connected, so it
     * reports 0, as do targets and configurations without a worker. */
    {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
        const int32_t batch = 1;
        const uint16_t row = 128;
        const uint16_t out_ch = 256;
#else
        /* Splits on fully connected with the worker, so no scratch. */
        const int32_t batch = 4;
        const uint16_t row = 8;
        const uint16_t out_ch = 192;
#endif
        const bool restart = esp_nn_dual_core_active() && !esp_nn_test_worker_shared;
        if (restart) {
            esp_nn_test_note_worker_stack();
            esp_nn_dual_core_disable();
        }
        const int off_size = esp_nn_get_fc_batch_scratch_size(batch, row, out_ch);
        if (restart) {
            esp_nn_dual_core_enable();
            if (!esp_nn_dual_core_active()) {
                TEST_FAIL("[fc_scratch_worker_off] the dual-core worker did not restart\n");
            }
        }
        data_dims_t in_dims = { .width = 1, .height = batch, .channels = row };
        data_dims_t filt_dims = { .width = 1, .height = 1, .channels = row };
        data_dims_t out_dims = { .width = 1, .height = batch, .channels = out_ch };
        conv_params_t conv_params = {
            .stride = { .width = 1, .height = 1 },
            .padding = { .width = 0, .height = 0 },
            .dilation = { .width = 1, .height = 1 },
            .activation = { .min = -128, .max = 127 },
        };
        int want = 0;
#if defined(ESP_NN_FC_BATCH_VIA_CONV)
#if ESP_NN_FC_WORKER_POSSIBLE && defined(CONFIG_IDF_TARGET_ESP32S3)
        want = esp_nn_get_conv_scratch_size(&in_dims, &filt_dims, &out_dims,
                                            &conv_params);
#endif
#endif
        (void) in_dims;
        (void) filt_dims;
        (void) out_dims;
        (void) conv_params;
        if (off_size != want) {
            TEST_FAIL("[fc_scratch_worker_off] size=%d want=%d\n", off_size, want);
        } else if (want == 0 || !esp_nn_dual_core_active()) {
            TEST_PASS("[fc_scratch_worker_off] size=%d\n", off_size);
        } else {
            int8_t *in_o = ESP_NN_TEST_ALLOC((size_t) batch * row + 32);
            int8_t *flt_o = ESP_NN_TEST_ALLOC((size_t) row * out_ch + 32);
            int8_t *out_o = ESP_NN_TEST_ALLOC((size_t) batch * out_ch + 32);
            int8_t *ref = ESP_NN_TEST_ALLOC((size_t) batch * out_ch);
            int32_t *mult = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
            int32_t *shift = ESP_NN_TEST_ALLOC((size_t) out_ch * sizeof(int32_t));
            void *scratch_raw = ESP_NN_TEST_ALLOC((size_t) off_size + 32);
            if (!in_o || !flt_o || !out_o || !ref || !mult || !shift ||
                    !scratch_raw) {
                TEST_SKIP("[fc_scratch_worker_off] alloc failed\n");
            } else {
                int8_t *input = (int8_t *) (((uintptr_t) in_o + 15) & ~(uintptr_t) 15);
                int8_t *filter = (int8_t *) (((uintptr_t) flt_o + 15) & ~(uintptr_t) 15);
                int8_t *out = (int8_t *) (((uintptr_t) out_o + 15) & ~(uintptr_t) 15);
                void *scratch = (void *) (((uintptr_t) scratch_raw + 15) & ~(uintptr_t) 15);
                for (int i = 0; i < batch * row; i++) {
                    input[i] = (int8_t) (rand() & 0xff);
                }
                for (int i = 0; i < row * out_ch; i++) {
                    filter[i] = (int8_t) (rand() & 0xff);
                }
                for (int i = 0; i < out_ch; i++) {
                    mult[i] = 0x40000000 + (rand() & 0xfffff);
                    shift[i] = -8;
                }
                for (int b = 0; b < batch; b++) {
                    esp_nn_fully_connected_per_ch_s8_ansi(input + b * row, 3, row,
                            filter, 0, NULL, ref + b * out_ch, out_ch, -2,
                            shift, mult, -128, 127);
                }
                memset(out, 0x55, (size_t) batch * out_ch);
                const int took = FC_1X1_VIA_CONV(input, 3, row, filter, 0, NULL,
                        out, out_ch, -2, shift, mult, -128, 127, batch,
                        scratch, (size_t) off_size);
                const int mismatch = memcmp(out, ref, (size_t) batch * out_ch);
                if (took != 1 || mismatch != 0) {
                    TEST_FAIL("[fc_scratch_worker_off] size=%d took=%d mismatch=%d\n",
                              off_size, took, mismatch != 0);
                } else {
                    TEST_PASS("[fc_scratch_worker_off] size=%d ran the 1x1\n",
                              off_size);
                }
            }
            free(in_o);
            free(flt_o);
            free(out_o);
            free(ref);
            free(mult);
            free(shift);
            free(scratch_raw);
        }
    }
}
