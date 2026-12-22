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
#include <malloc.h>
#include <inttypes.h>

#include <esp_nn.h>
#include <esp_nn_multicore.h>
#include "test_utils.h"

#if ESP_NN_DUAL_CORE_SUPPORTED
#include "esp_heap_caps.h"
#endif

/* Scratch guard: sized to absorb an overflow, not just detect it */
#define SCRATCH_GUARD_SZ    (32 * 1024)
#define SCRATCH_GUARD_BYTE  0x5a

/*
 * Gate cases of the ESP32 MAC16 fused requant: per layer (conv) or per
 * channel (depthwise), bias and shift on both sides of each limit. Inputs
 * are 127 with in_offset 128, and each filter has the sign of its bias, so
 * |sum + bias| is at its largest. An overflow past a limit flips the sign
 * of the result, which the reference compare catches. Other targets run
 * the same cases against the reference.
 */
typedef struct {
    const char *name;
    int in_wd, in_ht, in_ch, out_ch, f_wd, f_ht, pad;
    int32_t bias[8];        /* repeated over the output channels */
    int32_t shift[8];       /* repeated over the output channels */
} gate_case_t;

static void *gate_alloc(size_t n)
{
    return ESP_NN_TEST_ALLOC(n + 16);
}

static void run_gate_case(const gate_case_t *g, bool depthwise)
{
    const int out_wd = g->pad ? g->in_wd : g->in_wd - g->f_wd + 1;
    const int out_ht = g->pad ? g->in_ht : g->in_ht - g->f_ht + 1;
    const int f_ch = depthwise ? 1 : g->in_ch;
    const int in_size = g->in_wd * g->in_ht * g->in_ch;
    const int out_size = out_wd * out_ht * g->out_ch;
    const int f_size = g->f_wd * g->f_ht * f_ch * g->out_ch;
    int8_t *input = gate_alloc(in_size), *filter = gate_alloc(f_size);
    int8_t *out_c = gate_alloc(out_size), *out_opt = gate_alloc(out_size);
    int32_t *bias = gate_alloc(g->out_ch * 4), *shift = gate_alloc(g->out_ch * 4);
    int32_t *mult = gate_alloc(g->out_ch * 4);
    void *scratch = NULL;
    if (!input || !filter || !out_c || !out_opt || !bias || !shift || !mult) {
        TEST_SKIP("gate [%s] allocations failed\n", g->name);
        goto gate_cleanup;
    }
    for (int oc = 0; oc < g->out_ch; oc++) {
        bias[oc] = g->bias[oc % 8];
        shift[oc] = g->shift[oc % 8];
        mult[oc] = 0x7fff0000 - oc;
    }
    memset(input, 127, in_size);
    /* filter layout: conv [oc][fy][fx][ic], depthwise [fy][fx][oc] */
    for (int i = 0; i < f_size; i++) {
        const int oc = depthwise ? i % g->out_ch : i / (f_size / g->out_ch);
        filter[i] = bias[oc] < 0 ? -128 : 127;
    }
    const data_dims_t in_dims = {.width = g->in_wd, .height = g->in_ht, .channels = g->in_ch, 1};
    const data_dims_t out_dims = {.width = out_wd, .height = out_ht, .channels = g->out_ch, 1};
    const data_dims_t f_dims = {.width = g->f_wd, .height = g->f_ht, .channels = f_ch, 1};
    const quant_data_t q = {.shift = shift, .mult = mult};
    int size;
    if (depthwise) {
        const dw_conv_params_t prm = {.in_offset = 128, .out_offset = -128, .ch_mult = 1,
                                      .stride = {1, 1}, .padding = {g->pad, g->pad},
                                      .dilation = {0, 0}, .activation = {-128, 127}};
        size = esp_nn_get_depthwise_conv_scratch_size(&in_dims, &f_dims, &out_dims, &prm);
        scratch = size > 0 ? gate_alloc(size) : NULL;
        if (size > 0 && !scratch) {
            TEST_SKIP("gate [%s] scratch allocation failed\n", g->name);
            goto gate_cleanup;
        }
        esp_nn_set_depthwise_conv_scratch_buf(scratch);
        esp_nn_depthwise_conv_s8_ansi(&in_dims, input, &f_dims, filter, bias, &out_dims,
                                      out_c, &prm, &q);
        esp_nn_depthwise_conv_s8(&in_dims, input, &f_dims, filter, bias, &out_dims,
                                 out_opt, &prm, &q);
        esp_nn_set_depthwise_conv_scratch_buf(NULL);
    } else {
        const conv_params_t prm = {.in_offset = 128, .out_offset = -128,
                                   .stride = {1, 1}, .padding = {g->pad, g->pad},
                                   .dilation = {0, 0}, .activation = {-128, 127}};
        size = esp_nn_get_conv_scratch_size(&in_dims, &f_dims, &out_dims, &prm);
        scratch = size > 0 ? gate_alloc(size) : NULL;
        if (size > 0 && !scratch) {
            TEST_SKIP("gate [%s] scratch allocation failed\n", g->name);
            goto gate_cleanup;
        }
        esp_nn_set_conv_scratch_buf(scratch);
        esp_nn_conv_s8_ansi(&in_dims, input, &f_dims, filter, bias, &out_dims, out_c, &prm, &q);
        esp_nn_conv_s8(&in_dims, input, &f_dims, filter, bias, &out_dims, out_opt, &prm, &q);
        esp_nn_set_conv_scratch_buf(NULL);
    }
    if (CHECK_EQUAL(out_c, out_opt, out_size)) {
        TEST_PASS("gate [%s] passed\n", g->name);
    } else {
        TEST_FAIL("gate [%s] failed\n", g->name);
    }
gate_cleanup:
    free(input); free(filter); free(out_c); free(out_opt);
    free(bias); free(shift); free(mult); free(scratch);
}

/* x256 bias limit of a conv layer: (1 << 23) - filter_len * 255 * 128 */
#define GATE_LIM256(flen) ((1 << 23) - (flen) * 255 * 128)
/* the same for the 3x3 depthwise (DW_BIAS256_MAX) */
#define GATE_DW_LIM ((1 << 23) - 9 * 255 * 128)

static void run_conv_gate_cases(void)
{
    const int32_t l = GATE_LIM256(8);           /* 1x1 on 8 channels */
    const int32_t w = (1 << 28);                /* wide path: |bias| <= 2^28 */
    const gate_case_t cases[] = {
        {"conv x256 bias lim - 1", 4, 4, 8, 8, 1, 1, 0,
         {l - 1, -(l - 1), l - 1, -(l - 1), l - 1, -(l - 1), l - 1, -(l - 1)},
         {-15, -15, -15, -15, -15, -15, -15, -15}},
        {"conv x256 bias +lim", 4, 4, 8, 8, 1, 1, 0,
         {l, l - 1, l - 1, l - 1, l - 1, l - 1, l - 1, l - 1},
         {-15, -15, -15, -15, -15, -15, -15, -15}},
        {"conv x256 bias -lim", 4, 4, 8, 8, 1, 1, 0,
         {-l, -(l - 1), -(l - 1), -(l - 1), -(l - 1), -(l - 1), -(l - 1), -(l - 1)},
         {-15, -15, -15, -15, -15, -15, -15, -15}},
        {"conv x256 bias +-(lim + 1)", 4, 4, 8, 8, 1, 1, 0,
         {l + 1, -(l + 1), 0, 0, 0, 0, 0, 0},
         {-15, -15, -15, -15, -15, -15, -15, -15}},
        {"conv shift -15 and -16", 4, 4, 8, 8, 1, 1, 0,
         {1000, -1000, 1000, -1000, 1000, -1000, 1000, -1000},
         {-15, -16, -15, -16, -15, -16, -15, -16}},
        {"conv wide shift -20, bias +-2^28", 5, 5, 32, 8, 3, 3, 1,
         {w, -w, w - 1, -(w - 1), 0, 1, -1, 7},
         {-20, -20, -20, -20, -20, -20, -20, -20}},
        {"conv wide shift -21", 5, 5, 32, 8, 3, 3, 1,
         {w, -w, 0, 0, 0, 0, 0, 0},
         {-20, -21, -20, -21, -20, -21, -20, -21}},
        {"conv wide bias +-(2^28 + 1)", 5, 5, 32, 8, 3, 3, 1,
         {w + 1, -(w + 1), w, -w, 0, 0, 0, 0},
         {-20, -20, -20, -20, -20, -20, -20, -20}},
        {"conv shift 0 and 1", 4, 4, 8, 8, 1, 1, 0,
         {100, -100, 100, -100, 100, -100, 100, -100},
         {0, 1, 0, 1, 0, 1, 0, 1}},
    };
    for (int i = 0; i < (int) (sizeof(cases) / sizeof(cases[0])); i++) {
        run_gate_case(&cases[i], false);
    }
}

static void run_dw_gate_cases(void)
{
    const int32_t m = GATE_DW_LIM;
    const gate_case_t cases[] = {
        {"depthwise bias +-(lim - 1), +-lim, +-(lim + 1)", 6, 6, 16, 16, 3, 3, 1,
         {m - 1, -(m - 1), m, -m, m + 1, -(m + 1), 0, 0},
         {-15, -15, -15, -15, -15, -15, -15, -15}},
        {"depthwise shift -15, -16, -20, -21, 0, 1", 6, 6, 16, 16, 3, 3, 1,
         {1000, -1000, 1000, -1000, 1000, -1000, 1000, -1000},
         {-15, -16, -20, -21, 0, 1, -15, -16}},
    };
    for (int i = 0; i < (int) (sizeof(cases) / sizeof(cases[0])); i++) {
        run_gate_case(&cases[i], true);
    }
}

void esp_nn_depthwise_conv_s8_test()
{
    int8_t *input = NULL, *filter_data = NULL;
    int8_t *out_data_c = NULL, *out_data_opt = NULL;
    int32_t *bias = NULL;
    int32_t input_offset = 5; /* some number in [-128, 127] */
    int32_t out_offset = 7;
    int32_t activation_min = -125;
    int32_t activation_max = 120;
    void *scratch_buf = NULL;
    void *preferred_depthwise_scratch = NULL;

    /* independent variables */
    int input_wd, input_ht, channels;
    uint16_t filter_ht, filter_wd, ch_mult, out_wd, out_ht;
    uint16_t pad_wd, pad_ht, stride_wd, stride_ht;

    printf("\n######## Running %s ##########\n", __FUNCTION__);
    // The 27-32 block carries the large channel counts that regressed the P4
    // PIE path: its offset/bias workspace used to stop at 256 channels and
    // silently produced incorrect results above that limit.
    for (int itr = 0; itr < 88; itr++) {
        bool no_bias = false;
        /* Defaults. 53-56 use the full activation range and other offsets. */
        out_offset = 7;
        activation_min = -125;
        activation_max = 120;
        /* Explicit output dims (0 = derive from pad/stride below). Needed for
         * TFLite-style asymmetric "SAME" padding where only the leading
         * (top/left) padding is passed in and trailing padding is implicit. */
        uint16_t force_out_wd = 0, force_out_ht = 0;
        scratch_buf = NULL;
        esp_nn_set_depthwise_conv_scratch_buf(NULL);

        /* prepare data */
        switch (itr) {
        case 0: // (ch_mult 1, (channels % 16) = 0), filter (3,3), pad (0,0)
            input_wd = 18;
            input_ht = 18;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 1: // (ch_mult 1, (channels % 16) = 0), filter (3,3), pad (1,1)
            input_wd = 10;
            input_ht = 10;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 2: // (ch_mult 1, (channels % 8) = 0), filter (3,3), pad (1,1)
            input_wd = 10;
            input_ht = 10;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 24;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 3: // other filter sizes (ch_mult 1, (channels % 8) = 0)
            input_wd = 10;
            input_ht = 10;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 24;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 4: // other filter sizes (ch_mult 8 = 0)
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 8;
            channels = 4;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 5: // other filter sizes (ch_mult 8 = 0)
            input_wd = 12;
            input_ht = 12;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 8;
            channels = 4;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 6: // other filter sizes (ch_mult 4 = 0)
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 4;
            channels = 4;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 7: // (ch_mult 1, (channels % 16) = 0), filter (3,3), pad (0,0)  stride (2,2)
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 8: // same as case 7, with large parameters (reduced for non-PSRAM boards)
            input_wd = 28;
            input_ht = 28;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 64;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 9: // (ch_mult 1, (channels % 16) = 0), filter (3,3), pad (0,0)  stride (2,2)
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 15: // ch=8, 3x3, pad=1 (person_detection model layer, ch<12 path)
            input_wd = 48;
            input_ht = 48;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 8;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 16: // ch=8, 3x3, pad=0, stride=2 (another ch<12 variant)
            input_wd = 12;
            input_ht = 12;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 8;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 17: // ch_mult 1, 3x3 padded, bias == NULL
            input_wd = 8;
            input_ht = 8;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            no_bias = true;
            break;
        case 18: // asymmetric "SAME" padding as TFLite generates it (3x3, stride 2)
            input_wd = 49;
            input_ht = 20;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_ht = 10; /* SAME: ceil(20/2); derived VALID value would be 9 */
            break;
        case 19: // time-major dw (3,1), SAME pad, big enough to tile the s16 path
            input_wd = 1;
            input_ht = 384;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 128;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 27: // Moonshine depthwise shape: 384 channels, padded
            input_wd = 9;
            input_ht = 5;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 384;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 23: // as 19, but with an ALIGNED filter: exercises the int8 (K,1) path
            input_wd = 1;
            input_ht = 384;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 128;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 24: // as 20, aligned filter, stride 2
            input_wd = 1;
            input_ht = 192;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 256;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 2;
            break;
        case 25: // aligned (5,1): the kernel loops over taps, so K != 3 must work
            input_wd = 1;
            input_ht = 256;
            filter_ht = 5;
            filter_wd = 1;
            ch_mult = 1;
            channels = 128;
            pad_wd = 0;
            pad_ht = 2;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 26: // aligned (3,1) with bias == NULL
            input_wd = 1;
            input_ht = 128;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 256;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            no_bias = true;
            break;
        case 20: // same, stride 2, 256 channels
            input_wd = 1;
            input_ht = 192;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 256;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 2;
            break;
        case 21: // (3,1) with channels % 16 == 8. Cases 19/20 use 128 and
                 // 256, both multiples of 16, which is why the misaligned row
                 // start in the tiled converter went unnoticed: wrong results,
                 // no fault. Fails without the alignment guard.
            input_wd = 1;
            input_ht = 384;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 168;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 28: // Moonshine depthwise shape: 640 channels, padded
            input_wd = 5;
            input_ht = 3;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 640;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 22: // same, larger 8-mod-16 count and stride 2
            input_wd = 1;
            input_ht = 192;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 328;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 2;
            break;
        case 29: // 384 channels, stride two and a deliberately unaligned input
            input_wd = 9;
            input_ht = 5;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 384;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 30: // 640 channels with no bias
            input_wd = 5;
            input_ht = 3;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 640;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            no_bias = true;
            break;
        case 31: // 264 channels: above the old 256 workspace limit AND
                 // channels % 16 == 8. Every other large-channel case is a
                 // multiple of 16; an 8-mod-16 count is what exposed silent
                 // corruption in the S3 depthwise tiled path, so the PIE
                 // paths get the same guard case.
            input_wd = 9;
            input_ht = 5;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 264;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 33: // padded input above the 40 KB monolithic limit (42x42x32 =
                 // 56 KB): S3 strip-tiles, several output rows per strip,
                 // last strip partial (40 % rows_per_strip != 0 in general)
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 34: // same class, odd size and stride 2: strip row advance of
                 // stride * n_out, bottom pad row inside the last strip
            input_wd = 41;
            input_ht = 41;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 35: // width 1, 8 channels: 8-byte rows on the s16 tiled path
                 // (too large for the untiled s16 scratch), 3x1 SAME
            input_wd = 1;
            input_ht = 3072;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 8;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 36: // as 35 with a 1x1 filter
            input_wd = 1;
            input_ht = 3072;
            filter_ht = 1;
            filter_wd = 1;
            ch_mult = 1;
            channels = 8;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 37: // 5x5, some channels shift left: the S3 KxK general requant
            input_wd = 11;
            input_ht = 9;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 1;
            channels = 32;
            pad_wd = 2;
            pad_ht = 2;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 38: // 5x3 filter, 24 channels: the S3 KxK generic rows and an
                 // 8-channel tail group
            input_wd = 9;
            input_ht = 7;
            filter_ht = 3;
            filter_wd = 5;
            ch_mult = 1;
            channels = 24;
            pad_wd = 2;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 39: // 48 channels, left shifts in the middle 16-channel group
                 // only: the S3 KxK requant is chosen per group
            input_wd = 10;
            input_ht = 8;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 48;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 32: // 520 channels, 8 mod 16, stride 2
            input_wd = 9;
            input_ht = 5;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 520;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 40: // S3 KxK with misaligned input and output: the row copies
                 // and the staged stores
            input_wd = 11;
            input_ht = 9;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 1;
            channels = 32;
            pad_wd = 2;
            pad_ht = 2;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 41: // S3 KxK, biases on both sides of the 2^29 bound between
                 // the fast and the general requant
            input_wd = 8;
            input_ht = 8;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 42: // S3 KxK, 31 taps of -128 * -128: the QACC lane limit
            input_wd = 40;
            input_ht = 3;
            filter_ht = 1;
            filter_wd = 31;
            ch_mult = 1;
            channels = 16;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 43: // S3 KxK, padded, in_offset 128: pad taps are -128
        case 44: // S3 KxK, padded, in_offset -127: pad taps are 127
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            input_offset = (itr == 43) ? 128 : -127;
            break;
        case 45: // KxK shape with full-range activation limits and a positive
                 // out_offset: S3 must not take the KxK kernel
            input_wd = 8;
            input_ht = 8;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 46: // 1x1 filter (one tap), 48 channels, no padding: S3 KxK
                 // reads the input rows in place
            input_wd = 9;
            input_ht = 7;
            filter_ht = 1;
            filter_wd = 1;
            ch_mult = 1;
            channels = 48;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 47: // 1x1 filter, 24 channels, stride 2: S3 KxK through the
                 // ring (channels % 16 == 8)
            input_wd = 9;
            input_ht = 7;
            filter_ht = 1;
            filter_wd = 1;
            ch_mult = 1;
            channels = 24;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 48: // 3x1 filter on a 7-wide input, padded rows: S3 KxK
                 // generic rows through the ring
            input_wd = 7;
            input_ht = 9;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 40;
            pad_wd = 0;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 49: // 3x1 filter on a 6-wide input, no padding: S3 KxK
                 // generic rows in place
            input_wd = 6;
            input_ht = 9;
            filter_ht = 3;
            filter_wd = 1;
            ch_mult = 1;
            channels = 32;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 50: // 5x5, stride 2, no padding, aligned input: S3 KxK reads
                 // the input in place; the last input row and column are unused
            input_wd = 14;
            input_ht = 12;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 1;
            channels = 32;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 51: // as 50 with an unaligned input: the getter sized no ring,
                 // so S3 must not take the KxK kernel
            input_wd = 14;
            input_ht = 12;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 1;
            channels = 32;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 52: // pad (0,0) with SAME outputs: trailing pad only, so S3 KxK
                 // must copy through the ring
            input_wd = 16;
            input_ht = 16;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_wd = 8;
            force_out_ht = 8;
            break;
        /* 53-56: the ESP32 MAC16 3x3 depthwise with its fused requant
         * (activation [-128, 127], |out_offset| <= 128). */
        case 53: // stride 1, out_offset -128, in_offset 128, 10 channels,
                 // 9 output rows and 10 columns (not a multiple of 3)
            input_wd = 10; input_ht = 9; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 10; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 54: // stride 2, out_offset -128, 24 channels
            input_wd = 13; input_ht = 11; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 24; pad_wd = 1; pad_ht = 1;
            stride_wd = 2; stride_ht = 2;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 55: // stride 1, out_offset 3, 36 channels, no pad
            input_wd = 12; input_ht = 12; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 36; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = 3; activation_min = -128; activation_max = 127;
            break;
        case 56: // ch_mult 2, out_offset -128, stride 1
            input_wd = 8; input_ht = 8; filter_ht = 3; filter_wd = 3;
            ch_mult = 2; channels = 6; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 57: // in_offset -128, every input and filter -128, bias 8094000:
                 // |in + offset| = 256 must not overflow the x256 fused dot
            input_wd = 5; input_ht = 5; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 8; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 58: // in_offset 128, 16 channels: the 4-channel u8 widen
                 // (esp_nn_dw_widen_u8_esp32), stride 1, out_offset -128
            input_wd = 9; input_ht = 7; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 16; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 59: // in_offset 128, 8 channels, stride 2: the u8 widen
            input_wd = 11; input_ht = 9; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 8; pad_wd = 1; pad_ht = 1;
            stride_wd = 2; stride_ht = 2;
            out_offset = 3; activation_min = -128; activation_max = 127;
            break;
        /* 60-66: the P4/S31 ch_mult 1 kernel. 60-63 cover its square 5x5
         * pipeline and partial channel blocks, whose 16-byte output stores
         * land at odd addresses. 64-66 cover the edges of its vector requant. */
        case 60: // 5x5, 32 channels, pad 2
            input_wd = 9; input_ht = 9; filter_ht = 5; filter_wd = 5;
            ch_mult = 1; channels = 32; pad_wd = 2; pad_ht = 2;
            stride_wd = 1; stride_ht = 1;
            break;
        case 61: // 5x5, 25 channels (a 9-channel last block), pad 2, stride 2
            input_wd = 11; input_ht = 11; filter_ht = 5; filter_wd = 5;
            ch_mult = 1; channels = 25; pad_wd = 2; pad_ht = 2;
            stride_wd = 2; stride_ht = 2;
            break;
        case 62: // 3x3, 20 channels (a 4-channel tail), pad 1
            input_wd = 8; input_ht = 8; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 20; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 63: // 3x3, 44 channels (a 12-channel last block), no pad
            input_wd = 7; input_ht = 7; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 44; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 64: // 3x3 pad 1, shifts -15 to -20 and multipliers just inside the fast range
        case 65: // as 64, multipliers past the fast range and one shift of -21
        case 66: // 3x3 pad 1, in_offset 128: pad taps are -128
            input_wd = 8; input_ht = 8; filter_ht = 3; filter_wd = 3;
            ch_mult = 1; channels = 32; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 67-68: P4/S31 slab path on a map larger than the L2 cache (128 KB
         * in the test app): the band is capped, so several bands each copy
         * their own halo rows. */
        case 67: // 28x28x96, pad 1, stride 1: bands of 5 rows
            input_wd = 28;
            input_ht = 28;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 96;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 68: // 37x37x96 to 19x19, pad 1, stride 2: a shorter last band
            input_wd = 37;
            input_ht = 37;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 96;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 69: // 9x9x960, pad 1: over the L2 size, but a capped band would be 1 row, so not capped
            input_wd = 9;
            input_ht = 9;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 960;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 70: // one channel's multiplier above the PIE requant's range:
                 // on P4/S31 only its 16-channel block takes the scalar requant
            input_wd = 14;
            input_ht = 14;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 48;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 71: // as 70, stride 2, the out-of-range channel in a partial block
            input_wd = 15;
            input_ht = 15;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 40;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        /* 72-75: P4/S31 non-slab path, where full 16-channel blocks run
         * window, requant and store in one loop over chunks of up to 32
         * inner positions. Rows of 38 and 19 positions wrap inside a chunk. */
        case 72: // 40x40x24: a fused block and an 8-channel block
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 24;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 73: // 40x40x40 to 20x20, stride 2: two fused blocks and an 8-channel block
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 40;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 74: // 40x40x48, one channel past the PIE requant: its block takes the scalar requant
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 48;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 75: // 40x40x36: two fused blocks and 4 channels in scalar
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 36;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        /* 76-78: P4/S31 non-slab path with all channels in fused blocks:
         * the edge rows and columns run from padded slabs of their input. */
        case 76: // 40x40x32: edges on all four sides
            input_wd = 40;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 77: // 41x41x48 to 21x21, stride 2: edges on all four sides
            input_wd = 41;
            input_ht = 41;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 48;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 78: // 24 wide, 100 high, 32 channels: the side strips run in chunks
            input_wd = 24;
            input_ht = 100;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        /* 79-81: P4 two-core split by channels for maps of few rows: the
         * worker takes the first half of the 16-channel blocks. */
        case 79: // 7x7x72: 32 and 40 channels, an 8-channel block in the second half
            input_wd = 7;
            input_ht = 7;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 72;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 80: // 7x7x96, one channel past the PIE requant in the second half
            input_wd = 7;
            input_ht = 7;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 96;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 81: // 9x9x64 to 5x5, stride 2
            input_wd = 9;
            input_ht = 9;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 64;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 82: // 1-D, 1100 wide, 16 channels, 9-tap filter, pad 4: one slab
                 // row is over the slab limit, so the P4/S31 slab path is off
            input_wd = 1100;
            input_ht = 1;
            filter_ht = 1;
            filter_wd = 9;
            ch_mult = 1;
            channels = 16;
            pad_wd = 4;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 83: // 10x10x1032, no pad (non-slab path): the 8-channel tail
                 // moves back over blocks 63 and 64, and block 63 has a
                 // channel past the PIE requant
            input_wd = 10;
            input_ht = 10;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 1032;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 84: // 400x40x32, pad 1: the top and bottom strips are wider
                 // than the edge slab, so they run in chunks of columns
            input_wd = 400;
            input_ht = 40;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 32;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 85: // 3x3x8, 5x5 filter, pad 2, input misaligned by 3: on S3
                 // the s16 row tiles hold 5 rows, more than the input
            input_wd = 3;
            input_ht = 3;
            filter_ht = 5;
            filter_wd = 5;
            ch_mult = 1;
            channels = 8;
            pad_wd = 2;
            pad_ht = 2;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 86: // 2x2x8, 3x3 filter, pad 1, input misaligned by 3: the S3
                 // 3x3 8-channel branch sends it to the reference
            input_wd = 2;
            input_ht = 2;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 8;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 87: // 20x1x64, 6x9 filter, pad (2, 4), input misaligned by 3:
                 // on S3 the row tiles hold 9 rows of a 1-row input, about
                 // 20 KB more than the whole input
            input_wd = 20;
            input_ht = 1;
            filter_ht = 9;
            filter_wd = 6;
            ch_mult = 1;
            channels = 64;
            pad_wd = 2;
            pad_ht = 4;
            stride_wd = 1;
            stride_ht = 1;
            break;
        default:
            input_wd = 6;
            input_ht = 6;
            filter_ht = 3;
            filter_wd = 3;
            ch_mult = 1;
            channels = 16;
            stride_wd = rand() % 2 + 1;
            stride_ht = stride_wd;
            pad_wd = stride_wd == 1 ? 0 : rand() % 2;
            pad_ht = pad_wd;
            break;
        }

        /* prepare data */
        if (pad_wd) {
            out_wd = (input_wd + stride_wd - 1) / stride_wd;
        } else {
            out_wd = (input_wd + stride_wd - filter_wd) / stride_wd;
        }
        if (pad_ht) {
            out_ht = (input_ht + stride_ht - 1) / stride_ht;
        } else {
            out_ht = (input_ht + stride_ht - filter_ht) / stride_ht;
        }
        if (force_out_wd) {
            out_wd = force_out_wd;
        }
        if (force_out_ht) {
            out_ht = force_out_ht;
        }

        // if (itr == 9) {
            // expect the function to handle this gracefully
            // out_wd += 1;
            // out_ht += 1;
        // }
        int in_size = input_wd * input_ht * channels;
        int out_size = out_wd * out_ht * channels * ch_mult;
        int filter_size = filter_wd * filter_ht * channels * ch_mult + 4;
        int bias_size = channels * ch_mult + 1;
        int32_t *out_shift = ESP_NN_TEST_ALLOC(channels * ch_mult * sizeof(int32_t));
        int32_t *out_mult = ESP_NN_TEST_ALLOC(channels * ch_mult * sizeof(int32_t));

        int8_t *input_orig = ESP_NN_TEST_ALLOC(in_size + 32);
        int8_t *out_c_orig = ESP_NN_TEST_ALLOC(out_size + 32);
        int8_t *out_opt_orig = ESP_NN_TEST_ALLOC(out_size + 32);
        filter_data = ESP_NN_TEST_ALLOC(filter_size + 16);
        bias = ESP_NN_TEST_ALLOC(bias_size * 4);

        if (bias == NULL || input_orig == NULL || filter_data == NULL ||
                out_c_orig == NULL || out_opt_orig == NULL ||
                out_shift == NULL || out_mult == NULL) {
            TEST_SKIP("[%d] allocations failed\n", itr);
            goto dc_s8_cleanup;
        }

        input = (int8_t *) (((uint32_t) input_orig + 15) & ~15);
        if (itr == 21) {
            input += 1;
        } else if (itr == 40 || itr == 51 || itr == 85 || itr == 86 || itr == 87) {
            input += 3;
        }
        out_data_c = (int8_t *) (((uint32_t) out_c_orig + 15) & ~15);
        out_data_opt = (int8_t *) (((uint32_t) out_opt_orig + 15) & ~15);
        if (itr == 40) {
            out_data_c += 4;
            out_data_opt += 4;
        }

        /* Most cases pass filter_data + 4 deliberately, to keep the kernels
         * honest about unaligned filters. Cases 21-22 need an ALIGNED filter:
         * the int8 (K,1) path reads the caller's tensors in place, so it only
         * engages when input, output and filter are all 16-byte aligned, and
         * without an aligned case it would never be exercised here at all. */
        const bool want_aligned_filter = (itr >= 23) && (itr <= 26);
        int8_t *filter_arg = want_aligned_filter
                ? (int8_t *) ((((uint32_t) filter_data) + 15) & ~15)
                : filter_data + 4;

        /* Generate input data */
        for (int i = 0; i < in_size; ++i) {
            input[i] = rand() % 128;
        }

        /* Generate filter data */
        for (int i = 0; i < filter_size; ++i) {
            filter_data[i] = rand() % 256 - 128;
        }

        /* Generate bias data */
        for (int i = 0; i < channels * ch_mult; ++i) {
            bias[i + 1] = rand() % INT16_MAX; //0th index left for unalignment
            out_shift[i] = -8 + rand() % 3;
            out_mult[i] = 0x7eb0e200 + rand() % 50;
            if ((itr == 37 && i % 3 == 0) || (itr == 39 && i >= 16 && i < 32 && i % 5 == 0)) {
                out_shift[i] = 1;
                out_mult[i] = 0x40000000 + rand() % 50;
            }
            if (itr == 41) {
                /* folded bias around +-2^29, some lanes past it */
                const int32_t step = ((i % 4) - 2) * 300000;
                bias[i + 1] = (i & 1) ? (1 << 29) + step : -(1 << 29) - step;
            }
            if (itr == 64) {
                out_shift[i] = -15 - rand() % 6;
                out_mult[i] = 0x7fff7f00 + rand() % 0x100;
            } else if (itr == 65) {
                out_shift[i] = -15 - rand() % 6;
                out_mult[i] = 0x7fff8000 + rand() % 50;
            }
        }
        if (itr == 42) {
            for (int i = 0; i < in_size; ++i) {
                input[i] = -128;
            }
            for (int i = 0; i < filter_size; ++i) {
                filter_data[i] = -128;
            }
        }
        if (itr == 65) {
            out_shift[channels * ch_mult - 1] = -21;
        }
        if (itr == 70) {
            out_mult[17] = 0x7fffc000;
        } else if (itr == 71) {
            out_mult[35] = 0x7fffffff;
        } else if (itr == 74) {
            out_mult[20] = 0x7fffffff;
        } else if (itr == 80) {
            out_mult[70] = 0x7fffffff;
        } else if (itr == 83) {
            out_mult[1020] = 0x7fffffff;
        }
        if (itr == 57) {
            memset(input, -128, in_size);
            memset(filter_arg, -128, filter_wd * filter_ht * channels * ch_mult);
            for (int i = 0; i < channels * ch_mult; ++i) {
                bias[i + 1] = 8094000;
            }
        }

        data_dims_t input_dims = {.width = input_wd, .height = input_ht, .channels = channels, 1};
        data_dims_t output_dims = {.width = out_wd, .height = out_ht, .channels = channels * ch_mult, 1};
        data_dims_t filter_dims = {.width = filter_wd, .height = filter_ht, 0, 0};
        const int32_t test_input_offset = itr == 21 ? 0 :
                                          itr == 53 || itr == 58 || itr == 59 || itr == 66 ? 128 :
                                          itr == 57 ? -128 : input_offset;
        const int32_t test_act_min = itr == 45 ? INT32_MIN : activation_min;
        const int32_t test_act_max = itr == 45 ? INT32_MAX : activation_max;
        dw_conv_params_t conv_params = {.in_offset = test_input_offset, .out_offset = out_offset, .ch_mult = ch_mult,
                                        .stride = {stride_wd, stride_ht}, .padding = {pad_wd, pad_ht},
                                        .dilation = {0, 0}, .activation = {test_act_min, test_act_max}};
        quant_data_t quant_data = {.shift = out_shift, .mult = out_mult};

        int scratch_buf_size = esp_nn_get_depthwise_conv_scratch_size(&input_dims, &filter_dims,
                                                                      &output_dims, &conv_params);
#if CONFIG_NN_OPTIMIZED && (CONFIG_IDF_TARGET_ESP32P4 || CONFIG_IDF_TARGET_ESP32S31)
        /* The P4/S31 slab takes at most 16 KB: a 1-D map past that does not
         * ask for a slab of its whole width. */
        if (itr == 82 && scratch_buf_size > 4096) {
            TEST_FAIL("[%3d] scratch %d bytes for a 1-D map\n", itr, scratch_buf_size);
            goto dc_s8_cleanup;
        }
#endif
        /* No pre-check on the getter's size: a kernel that needs more than it
         * asked for trips the SCRATCH_GUARD, one that needs scratch when the
         * getter said 0 faults on the NULL buffer (reset after every case). */
        int8_t *scratch_guard = NULL;
        if (scratch_buf_size > 0) {
            scratch_buf = ESP_NN_TEST_ALLOC(scratch_buf_size + 16 + SCRATCH_GUARD_SZ);
            if (scratch_buf == NULL) {
                TEST_SKIP("[%d] scratch_buf alloc failed size %d\n",
                          itr, scratch_buf_size);
                goto dc_s8_cleanup;
            }
            int align_sz = 16 - (((int32_t) scratch_buf) & 0xf);
            scratch_guard = (int8_t *) scratch_buf + align_sz + scratch_buf_size;
            memset(scratch_guard, SCRATCH_GUARD_BYTE, SCRATCH_GUARD_SZ);
            esp_nn_set_depthwise_conv_scratch_buf(scratch_buf + align_sz);
        }
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
        if (itr >= 10 && itr <= 12) {
            preferred_depthwise_scratch = ESP_NN_TEST_ALLOC(scratch_buf_size + 32);
            if (preferred_depthwise_scratch == NULL) {
                TEST_SKIP("[%d] preferred scratch allocation failed\n", itr);
                goto dc_s8_cleanup;
            }
            uint8_t *preferred_aligned = (uint8_t *)
                    (((uintptr_t)preferred_depthwise_scratch + 15) & ~(uintptr_t)15);
            void *preferred = preferred_aligned + (itr == 11);
            size_t preferred_size = itr == 12 && scratch_buf_size > 0
                    ? (size_t)scratch_buf_size - 1
                    : (size_t)scratch_buf_size;
            esp_nn_set_depthwise_conv_preferred_scratch_buf_esp32s3(
                    preferred, preferred_size);
        } else if (itr == 13) {
            esp_nn_set_depthwise_conv_preferred_scratch_buf_esp32s3(NULL, 0);
        }
#endif

        /* enable profiler */
        profile_c_start();

        /* C function */
        const int32_t *bias_arg = no_bias ? NULL : (bias + 1);

        esp_nn_depthwise_conv_s8_ansi(&input_dims, input, &filter_dims, filter_arg,
                                      bias_arg, &output_dims, out_data_c, &conv_params, &quant_data);

        profile_c_end();
        profile_opt_start();

        /* Optimized function */
        esp_nn_depthwise_conv_s8(&input_dims, input, &filter_dims, filter_arg,
                                 bias_arg, &output_dims, out_data_opt, &conv_params, &quant_data);

        /* disable profiler */
        profile_opt_end();

        /* scan whole guard: extent, not just first hit */
        int overflow = 0;
        for (int i = 0; scratch_guard && i < SCRATCH_GUARD_SZ; i++) {
            if (scratch_guard[i] != (int8_t) SCRATCH_GUARD_BYTE) {
                overflow = i + 1;
            }
        }
        if (overflow) {
            TEST_FAIL("[%3d] scratch overflow: wrote at least %d bytes past"
                      " reported size %d [pad: (%d, %d), stride: (%d, %d), out: (%3d,%3d),"
                      " ch %3d]\n",
                      itr, overflow, scratch_buf_size, pad_wd, pad_ht,
                      stride_wd, stride_ht, out_wd, out_ht, channels);
            goto dc_s8_cleanup;
        }

        bool ret = CHECK_EQUAL(out_data_c, out_data_opt, out_size);
        if (ret == false) {
            TEST_FAIL("[%3d] failed [pad: (%d, %d), stride: (%d, %d)"
                      " out: (%3d,%3d), filter: (%d, %d,%3d), ch_mult %d]\n",
                      itr, pad_wd, pad_ht, stride_wd, stride_ht, out_wd, out_ht,
                      filter_wd, filter_ht, channels, ch_mult);
#if 0
            printf("Output: \n");
            PRINT_ARRAY_HEX(out_data_opt, out_size / out_ht, out_ht);
            printf("Expected: \n");
            PRINT_ARRAY_HEX(out_data_c, out_size / out_ht, out_ht);
            printf("Input:\n");
            PRINT_ARRAY_HEX(input, in_size / input_ht, input_ht);
            printf("Filter data:\n");
            PRINT_ARRAY_HEX(filter_data + 4, (filter_size - 4) / filter_ht, filter_ht);
            printf("bias data:\n");
            PRINT_ARRAY_INT(bias + 1, ch_mult * channels, 1);
#endif
            goto dc_s8_cleanup;
        }
        TEST_PASS("[%3d] passed [pad: (%d, %d), stride: (%d, %d)"
                  " out: (%3d,%3d), filter: (%d, %d,%3d), ch_mult %d]\n",
                  itr, pad_wd, pad_ht, stride_wd, stride_ht, out_wd,
                  out_ht, filter_wd, filter_ht, channels, ch_mult);

    dc_s8_cleanup:
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
        esp_nn_set_depthwise_conv_preferred_scratch_buf_esp32s3(NULL, 0);
#endif
        if (input_orig) {
            free(input_orig);
        }
        if (filter_data) {
            free(filter_data);
        }
        if (out_c_orig) {
            free(out_c_orig);
        }
        if (out_opt_orig) {
            free(out_opt_orig);
        }
        if (bias) {
            free(bias);
        }
        if (out_shift) {
            free(out_shift);
        }
        if (out_mult) {
            free(out_mult);
        }
        if (scratch_buf) {
            free(scratch_buf);
            scratch_buf = NULL;
        }
        if (preferred_depthwise_scratch) {
            free(preferred_depthwise_scratch);
            preferred_depthwise_scratch = NULL;
        }
        esp_nn_set_depthwise_conv_scratch_buf(NULL);
    }
    run_dw_gate_cases();
}

#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
/*
 * 1x1 convolutions without an ordinary scratch buffer. The kernel must return
 * with the output unwritten, or use the preferred scratch when the path has
 * one. The channel counts are not multiples of 16, because the ACCX kernel
 * runs those without scratch.
 */
static void run_conv_no_scratch_cases(void)
{
    static const struct {
        const char *name;
        uint16_t in_ch, out_ch;
        bool uses_preferred;
    } cases[] = {
        {"batched", 8, 8, true},
        {"OC-panel", 168, 152, true},   /* filter over 24 KB */
        {"fallback", 12, 8, false},     /* channels not a multiple of 8 */
    };
    for (int i = 0; i < (int) (sizeof(cases) / sizeof(cases[0])); i++) {
        const uint16_t in_ch = cases[i].in_ch, out_ch = cases[i].out_ch;
        const data_dims_t in_dims = {.width = 4, .height = 4, .channels = in_ch, 1};
        const data_dims_t out_dims = {.width = 4, .height = 4, .channels = out_ch, 1};
        const data_dims_t f_dims = {.width = 1, .height = 1, .channels = in_ch, 1};
        const conv_params_t prm = {.in_offset = 5, .out_offset = 3,
                                   .stride = {1, 1}, .padding = {0, 0},
                                   .dilation = {0, 0}, .activation = {-128, 127}};
        const int in_size = 4 * 4 * in_ch, out_size = 4 * 4 * out_ch;
        const int f_size = in_ch * out_ch;
        const int scratch_size = esp_nn_get_conv_scratch_size(&in_dims, &f_dims, &out_dims, &prm);

        int8_t *input = memalign(16, in_size);
        int8_t *filter = memalign(16, f_size);
        int8_t *out_c = memalign(16, out_size);
        int8_t *out_opt = memalign(16, out_size);
        int32_t *shift = malloc(out_ch * sizeof(int32_t));
        int32_t *mult = malloc(out_ch * sizeof(int32_t));
        void *preferred = memalign(16, scratch_size);
        if (!input || !filter || !out_c || !out_opt || !shift || !mult || !preferred) {
            TEST_SKIP("no scratch [%s] allocation failed\n", cases[i].name);
            goto no_scratch_cleanup;
        }
        for (int j = 0; j < in_size; j++) {
            input[j] = rand() % 256 - 128;
        }
        for (int j = 0; j < f_size; j++) {
            filter[j] = rand() % 256 - 128;
        }
        for (int j = 0; j < out_ch; j++) {
            shift[j] = -10;
            mult[j] = 0x7fff0000 - j;
        }
        const quant_data_t q = {.shift = shift, .mult = mult};

        /* out_c holds the expected output: first the fill, then the reference */
        memset(out_c, 0x5a, out_size);
        memset(out_opt, 0x5a, out_size);
        esp_nn_set_conv_scratch_buf(NULL);
        esp_nn_conv_s8(&in_dims, input, &f_dims, filter, NULL, &out_dims, out_opt, &prm, &q);
        const bool unwritten = CHECK_EQUAL(out_c, out_opt, out_size);

        if (cases[i].uses_preferred) {
            esp_nn_conv_s8_ansi(&in_dims, input, &f_dims, filter, NULL, &out_dims, out_c,
                                &prm, &q);
        }
        esp_nn_set_conv_preferred_scratch_buf_esp32s3(preferred, scratch_size);
        esp_nn_conv_s8(&in_dims, input, &f_dims, filter, NULL, &out_dims, out_opt, &prm, &q);
        esp_nn_set_conv_preferred_scratch_buf_esp32s3(NULL, 0);

        if (unwritten && CHECK_EQUAL(out_c, out_opt, out_size)) {
            TEST_PASS("no scratch [%s] passed\n", cases[i].name);
        } else {
            TEST_FAIL("no scratch [%s] failed\n", cases[i].name);
        }
no_scratch_cleanup:
        free(input); free(filter); free(out_c); free(out_opt);
        free(shift); free(mult); free(preferred);
    }
}
#endif

void esp_nn_conv_s8_test()
{
    int32_t input_offset = 5; /* some number in [-128, 127] */
    int32_t activation_min = -125;
    int32_t activation_max = 122;
    int32_t out_offset = 3;

    void *scratch_buf = NULL;
    void *preferred_scratch_buf = NULL;
    int8_t *input_orig = NULL;
    int8_t *out_c_orig = NULL;
    int8_t *out_opt_orig = NULL;
    int8_t *filter_data = NULL;
    int32_t *bias = NULL;
    int32_t *out_shift = NULL;
    int32_t *out_mult = NULL;

    /* independent variable */
    int in_wd, in_ht, in_channels, out_channels;
    uint16_t filter_ht, filter_wd, out_wd, out_ht;
    uint16_t pad_wd, pad_ht, stride_wd, stride_ht;

    printf("\n######## Running %s ##########\n", __FUNCTION__);
    for (int itr = 0; itr < 143; itr++) {
        int8_t *scratch_front = NULL; /* case 59: guard band before scratch */
        int8_t *scratch_guard = NULL; /* guard band after the reported size */
        /* Reset quant params to defaults each iteration */
        input_offset = 5;
        out_offset = 3;
        activation_min = -125;
        activation_max = 122;
        /* Explicit output dims (0 = derive from pad/stride below). Needed for
         * TFLite-style asymmetric "SAME" padding where only the leading
         * (top/left) padding is passed in and trailing padding is implicit. */
        uint16_t force_out_wd = 0, force_out_ht = 0;
        int groups = 1;

        switch (itr) {
        case 58: // 1x1 with more than 65535 positions: 32773x2 = 65546 (tail 2)
            in_wd = 32773; in_ht = 2; in_channels = 8; out_channels = 8;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* Input side smaller than the filter under TFLite SAME padding with
         * stride 2: the leading pad is 0, so (in - filter + pad) is negative.
         * Small in_channels sends these through the im2col path. */
        case 55: // 2x2x3 -> 1x1, 3x3 filter
            in_wd = 2; in_ht = 2; in_channels = 3; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            force_out_wd = 1; force_out_ht = 1;
            break;
        case 56: // 8x2x3 -> 4x1: only the height is smaller than the filter
            in_wd = 8; in_ht = 2; in_channels = 3; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            force_out_wd = 4; force_out_ht = 1;
            break;
        case 57: // 2x8x4 -> 1x4: only the width is smaller than the filter
            in_wd = 2; in_ht = 8; in_channels = 4; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            force_out_wd = 1; force_out_ht = 4;
            break;
        case 59: // 1x1 batched, 16 positions (tail 0), scratch 2 bytes off 16
            in_wd = 4; in_ht = 4; in_channels = 8; out_channels = 8;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 60: // general path, scratch 4 bytes off a 16-byte boundary
            in_wd = 6; in_ht = 6; in_channels = 6; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 66: // 1x1 with explicit pad 1: 4x4 -> 6x6, the border is pad only
            in_wd = 4; in_ht = 4; in_channels = 3; out_channels = 4;
            filter_ht = 1; filter_wd = 1; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            force_out_wd = 6; force_out_ht = 6;
            break;
        case 29: // grouped 1x1 conv (groups=4)
            in_wd = 8;
            in_ht = 8;
            in_channels = 64;
            out_channels = 128;
            groups = 4;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        /* yolo11n's four heaviest ESP32-S3 layers (813 ms of its 1581 ms of
         * convolution): all take the 3x3 path, which streams the whole filter
         * per output pixel. Kept here as the benchmark for that path. */
        case 43: // 26x26x128 -> 12x12x128 stride 2 (267 ms on S3)
            in_wd = 26; in_ht = 26; in_channels = 128; out_channels = 128;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        case 44: // 12x12x128 -> 12x12x64 stride 1 SAME (229 ms)
            in_wd = 12; in_ht = 12; in_channels = 128; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 45: // 14x14x128 -> 6x6x256 stride 2 (144 ms)
            in_wd = 14; in_ht = 14; in_channels = 128; out_channels = 256;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        case 46: // 6x6x256 -> 6x6x64 stride 1 SAME (73 ms)
            in_wd = 6; in_ht = 6; in_channels = 256; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* GitHub issue #36: the six CONV_2D layers of an LSTM-heavy audio
         * model on ESP32-S3 (3x3 SAME, in_ch 1/2/32, out_ch 32/64). The
         * reported 1.1.2 -> 1.2.6 slowdown did not reproduce on these layers;
         * they keep the paths it was about covered. in_ch 1 takes the general
         * path, in_ch 2 the small-window im2col path, in_ch 32 the staged 3x3
         * path (out_ch 32 below and 64 above the vectorized filter-sum gate). */
        case 47: // 3x3x1 -> 32
            in_wd = 32; in_ht = 16; in_channels = 1; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 48: // 3x3x32 -> 32
            in_wd = 32; in_ht = 16; in_channels = 32; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 49: // 3x3x32 -> 64
            in_wd = 32; in_ht = 16; in_channels = 32; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 50: // 3x3x2 -> 32
            in_wd = 32; in_ht = 16; in_channels = 2; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 51: // 3x3x32 -> 32, stride 2 (a strided variant of the same layer)
            in_wd = 32; in_ht = 16; in_channels = 32; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 2; stride_ht = 2;
            break;
        case 52: // 3x3x32 -> 64 on a wide, short map (time x frequency)
            in_wd = 96; in_ht = 8; in_channels = 32; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 53: // 1x1, filter misaligned by 5 (see case 17), 5x5 output: 25
                 // pixels, and each half of the dual-core row split is under
                 // 16, so every pixel takes the per-pixel XACC path on both
                 // cores. Case 17's 576 pixels all go through the 16-pixel
                 // batch and never reach it.
        case 54: // as 53 with 7x7 = 49 pixels: batched groups plus a tail
            in_wd = itr == 53 ? 5 : 7;
            in_ht = in_wd;
            in_channels = 32;
            out_channels = 32;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 42: // big-filter padded conv: pad 1, filter_wd * in_ch >= 16 and
                 // filter bytes > 96 KB, so the P4 dispatcher takes the dense
                 // tiled route (staged padding + OC-panel kernel per tile);
                 // 18 staged rows of 18 x 128 (41 KB) do not fit the 32 KB
                 // L1 budget, so tile_T < out_ht and several tiles run.
                 // Kept at ~28 MMAC: the ANSI reference of a bigger shape
                 // pushed the emulated c6/h2 runs past the CI time cap.
            in_wd = 16;
            in_ht = 16;
            in_channels = 128;
            out_channels = 96;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 41: // tiny window on a very wide row: one filter-height band of
                 // staged (channel-padded) rows exceeds the L1 tile budget.
                 // The getter and kernel must agree on the fallback tile.
            in_wd = 700;
            in_ht = 4;
            in_channels = 1;
            out_channels = 8;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 30: // grouped 3x3 conv, stride 2, pad 1 (groups=2)
            in_wd = 12;
            in_ht = 12;
            in_channels = 32;
            out_channels = 64;
            groups = 2;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 38: // depthwise-as-grouped conv (groups == in_channels, fpg = 1), pad 1
            in_wd = 6;
            in_ht = 6;
            in_channels = 128;
            out_channels = 128;
            groups = 128;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 31: // 1x1 with filter > L1 panel budget (OC-panel path, pos chunking)
            in_wd = 10;
            in_ht = 10;
            in_channels = 256;
            out_channels = 128;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 32: // 1x1 with an odd input depth: the QACC batch runs an odd tap
                 // count (33) and 24 pixels leave an 8-pixel per-pixel tail
            in_wd = 6;
            in_ht = 4;
            in_channels = 33;
            out_channels = 24;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 33: // yolo dense class: 3x3 stride 2 pad 0, 432-tap window through
                 // the 16-pixel QACC batch (dense no-pad route)
            in_wd = 14;              // filter_total 20736 > 16384 with in_offset != 0
            in_ht = 14;
            in_channels = 48;
            out_channels = 48;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 34: // yolo 1x1 class: large spatial, 400 pixels = 25 full QACC batches
            in_wd = 20;
            in_ht = 20;
            in_channels = 32;
            out_channels = 32;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 39: // TFLite SAME on an input narrower than the filter: 2x2 -> 3x3
                 // stride 2, out 1x1 with pad_before 0. No output window lies
                 // inside the input, so the im2col interior batch must be empty
                 // (a truncating (in - f) / s would claim pixel 0 as interior).
            in_wd = 2;
            in_ht = 2;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_wd = 1;
            force_out_ht = 1;
            break;
        case 40: // same shape, deep channels (window > im2col batch max):
                 // routes to the padded-xacc path, whose eff_wd/eff_ht must
                 // be 0, not 1. 272 x 16 keeps the S3 getter's filter
                 // scratch (~39 KB) allocatable on the test board while the
                 // 2448-element window still exceeds the im2col batch cap.
            in_wd = 2;
            in_ht = 2;
            in_channels = 272;
            out_channels = 16;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_wd = 1;
            force_out_ht = 1;
            break;
        case 35: // yolo first-layer class: 3 channels, im2col window
            in_wd = 21;
            in_ht = 21;
            in_channels = 3;
            out_channels = 16;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 36: // pad 1 stride 1: im2col with the interior rows batched, borders per pixel
            in_wd = 12;
            in_ht = 12;
            in_channels = 48;
            out_channels = 48;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 37: // asymmetric SAME pad (trailing pad > pad_wd), stride 2, batched interior
            in_wd = 13;
            in_ht = 13;
            in_channels = 48;
            out_channels = 48;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            force_out_wd = 7;
            force_out_ht = 7;
            break;
        case 0: // ch % 8 == 0 && filter (1,1), padding (0,0)
            in_wd = 10;
            in_ht = 10;
            in_channels = 64;
            out_channels = 64;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 1: // ch % 4 == 0 && (in_wd * in_ht) % 16 == 0
            in_wd = 4;
            in_ht = 4;
            in_channels = 20;
            out_channels = 8;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 2: // ch, filter (3x3x3)
            in_wd = 10;
            in_ht = 10;
            in_channels = 3;
            out_channels = 64;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 3: // remaining pad (0, 0)
            in_wd = 10;
            in_ht = 10;
            in_channels = 3;
            out_channels = 64;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 4: // unopt case
            in_wd = 10;
            in_ht = 10;
            in_channels = 12;
            out_channels = 64;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 5: // ch % 8 == 0 & stride (2,2)
            in_wd = 16;
            in_ht = 16;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 6: // ch % 8 == 0 && filter (1,1), padding (0,0)
            in_wd = 2;
            in_ht = 2;
            in_channels = 8;
            out_channels = 8;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 7: // ch == 3, pad (0, 0)
            in_wd = 112;
            in_ht = 112;
            in_channels = 3;
            out_channels = 16;
            filter_ht = 6;
            filter_wd = 6;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 8: // ch == 5, remaining pad (0, 0)
            in_wd = 8;
            in_ht = 8;
            in_channels = 5;
            out_channels = 16;
            filter_ht = 6;
            filter_wd = 6;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 9: //
            in_wd = 3;
            in_ht = 3;
            in_channels = 32;
            out_channels = 1;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 10: // needs right and bottom padding
            in_wd = 4;
            in_ht = 8;
            in_channels = 1;
            out_channels = 3;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 11: // needs right and bottom padding
            in_wd = 4;
            in_ht = 8;
            in_channels = 3;
            out_channels = 4;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 15: // 1x1 conv, large spatial, YOLO-like quant params
            in_wd = 48;
            in_ht = 48;
            in_channels = 32;
            out_channels = 32;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            // Override quant params to match YOLO Op[8]
            input_offset = 127;
            out_offset = 39;
            break;
        case 16: // 1x1, YOLO exact data: 48x48x32->32 with real filter/bias/quant
            in_wd = 48;
            in_ht = 48;
            in_channels = 32;
            out_channels = 32;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            input_offset = 127;
            out_offset = 39;
            activation_min = -128;
            activation_max = 127;
            break;
        case 17: // 1x1 conv with DELIBERATELY UNALIGNED filter + small out_shift
            // Tests both alignment (filter+5) AND transpose correctness (shift=-6 won't mask 8x error)
            in_wd = 24;
            in_ht = 24;
            in_channels = 32;
            out_channels = 32;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            input_offset = 110; /* typical YOLO value that exposed the bug */
            out_offset = 39;
            activation_min = -128;
            activation_max = 127;
            break;
        case 18: // asymmetric "SAME" padding as TFLite generates it (5x5, stride 2)
            in_wd = 8;
            in_ht = 8;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 5;
            filter_wd = 5;
            pad_wd = 1;
            pad_ht = 1;
            stride_wd = 2;
            stride_ht = 2;
            break;
        case 20: // "SAME" padding with zero leading pad, trailing pad implicit (3x3, stride 2)
            in_wd = 8;
            in_ht = 8;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_wd = 4; /* SAME: ceil(8/2) */
            force_out_ht = 4;
            break;
        case 21: // 2x2 "SAME" conv: last row/column fall in implicit trailing pad
            in_wd = 8;
            in_ht = 8;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 2;
            filter_wd = 2;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            force_out_wd = 8; /* SAME: same size as input */
            force_out_ht = 8;
            break;
        case 22: // Small-spatial pointwise workload: 3x5x640 -> 240
            in_wd = 5;
            in_ht = 3;
            in_channels = 640;
            out_channels = 240;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 23: // Small-spatial pointwise workload: 3x5x240 -> 640
            in_wd = 5;
            in_ht = 3;
            in_channels = 240;
#if CONFIG_IDF_TARGET_ESP32S3
            /* Keep the S3 unit-test allocation within its internal-memory heap. */
            out_channels = 256;
#else
            out_channels = 640;
#endif
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 24: // Small-spatial pointwise workload: 3x5x160 -> 640
            in_wd = 5;
            in_ht = 3;
            in_channels = 160;
            out_channels = 640;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 26: // as the small-spatial cases but in_channels % 16 == 8: each
                 // filter row (in_channels bytes) starts 8-byte aligned on
                 // alternate rows - the case the aligned/unaligned dot choice
                 // has to get right.
            in_wd = 5;
            in_ht = 3;
            in_channels = 264;
            out_channels = 640;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 25: // Large filter with zero input offset and no bias
            in_wd = 5;
            in_ht = 3;
            in_channels = 640;
            out_channels = 240;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            input_offset = 0;
            break;
        case 27: // Batched tail using an aligned caller-owned workspace
        case 28: // Batched tail with an unaligned preferred-buffer fallback
            in_wd = 5;
            in_ht = 3;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        case 19: // asymmetric "SAME" padding as TFLite generates it (3x3, stride 2)
            in_wd = 7;
            in_ht = 8;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 3;
            filter_wd = 3;
            pad_wd = 1;
            pad_ht = 0;
            stride_wd = 2;
            stride_ht = 2;
            force_out_ht = 4; /* SAME: ceil(8/2); derived VALID value would be 3 */
            break;
        /* 61-65: in_offset -128. Then -in_offset (128) does not fit int8, so a
         * pad cell cannot be stored as -in_offset. 61, 62, 65 are padded;
         * 63 and 64 are the unpadded controls. */
        case 61: // 3x3 pad 1, in_ch 8
            in_wd = 4; in_ht = 4; in_channels = 8; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128;
            break;
        case 62: // 3x3 pad 1, in_ch 3
            in_wd = 5; in_ht = 5; in_channels = 3; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128;
            break;
        case 63: // 3x3 no pad
            in_wd = 4; in_ht = 4; in_channels = 8; out_channels = 8;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128;
            break;
        case 64: // 1x1, in_ch not a multiple of 8
            in_wd = 4; in_ht = 4; in_channels = 12; out_channels = 8;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128;
            break;
        case 65: // 3x3 pad 1, filter over 96 KB
            in_wd = 6; in_ht = 6; in_channels = 64; out_channels = 192;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128;
            break;
        /* 67-69: the P4/S31 16-pixel 1x1 batch, whose transpose runs whole
         * 16-channel blocks on PIE and a last block that overlaps the one
         * before. 67 and 68 have 2 output rows, so the dual-core row split
         * does not run and one core takes the 16-pixel batch. */
        case 67: // in_ch 24: one block and an overlapping last block, 20 pixels
            in_wd = 10; in_ht = 2; in_channels = 24; out_channels = 16;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 68: // in_ch 40: two blocks and an overlapping last block
            in_wd = 10; in_ht = 2; in_channels = 40; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 69: // in_ch 48 with the input 3 bytes off a 16-byte boundary
            in_wd = 6; in_ht = 6; in_channels = 48; out_channels = 16;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 70-71: dual-core row split cases the P4/S31 1x1 keeps although
         * the worker's half is under 16 pixels. */
        case 70: // 16 pixels, 66 KB filter: filter-major on both halves
            in_wd = 4; in_ht = 4; in_channels = 264; out_channels = 256;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 71: // 6x5: the caller's 18 pixels keep the 16-pixel batch
            in_wd = 6; in_ht = 5; in_channels = 24; out_channels = 32;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 72-73: requant params mixed across channels (see below), so the
         * ESP32-S3 ACCX and fast requant paths run beside their fallbacks. */
        case 72: // 1x1, 48 KB filter: OC panels and position chunks, where
                 // only the last channels are outside the fast requant
            in_wd = 10; in_ht = 10; in_channels = 128; out_channels = 384;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 73: // small-map 3x3, fast and exact requant per channel
            in_wd = 6; in_ht = 6; in_channels = 256; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 74-80: dual-core splits on ESP32-S3. The test app enables dual core,
         * so these take the split with uneven halves and tails. */
        case 74: // 1x1 batched: 63 positions split 24 / 39 (tail 7)
            in_wd = 7; in_ht = 9; in_channels = 32; out_channels = 48;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 75: // 1x1 ACCX over 96 channels: 121 positions split 56 / 65
            in_wd = 11; in_ht = 11; in_channels = 128; out_channels = 64;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 76: // staged 3x3 under two chunks: output channels split 16 / 24
            in_wd = 6; in_ht = 6; in_channels = 64; out_channels = 40;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 77: // small-map 3x3: output channels split 32 / 40
            in_wd = 6; in_ht = 6; in_channels = 256; out_channels = 72;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 78: // im2col: 143 positions split 64 / 79, mid-row, padded edges
            in_wd = 13; in_ht = 11; in_channels = 3; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 79: // staged 3x3, large filter: 81 positions split 32 / 49
                 // (chunks of 32, so the second half ends in a tail of 17).
                 // in_channels % 32 != 0 keeps it off the small-map path.
            in_wd = 9; in_ht = 9; in_channels = 112; out_channels = 88;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 80: // staged 3x3 under two chunks, zero-padded filter copy
                 // (in_channels % 16 == 8): output channels split 16 / 16
            in_wd = 6; in_ht = 6; in_channels = 24; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 81-84: the P4/S31 lanes-as-channels kernel (window row of 2 to 31
         * bytes, 16 to 48 output channels, at least 256 output pixels). The
         * maps keep at least 256 pixels in each half of the dual-core row
         * split, so the kernel runs with the worker active too.
         * 85-86: 8-byte tile stores to an output that is not 8-byte
         * aligned. */
        case 81: // 8x1 filter on 2 channels: a 2-byte window row and a
                 // 16-byte window, the shortest the kernel takes, pad 1,
                 // 532 pixels
            in_wd = 19; in_ht = 28; in_channels = 2; out_channels = 16;
            filter_ht = 8; filter_wd = 1; pad_wd = 0; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 82: // 2x1 filter on 31 channels: a 31-byte window row, 520
                 // pixels
            in_wd = 13; in_ht = 40; in_channels = 31; out_channels = 32;
            filter_ht = 2; filter_wd = 1; pad_wd = 0; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 83: // 3x3 on 3 channels, SAME stride 2 with only a trailing pad
            in_wd = 32; in_ht = 64; in_channels = 3; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            force_out_wd = 16; force_out_ht = 32;
            break;
        case 84: // as 83 padded, 48 channels, last shift out of the fast range
            in_wd = 33; in_ht = 65; in_channels = 3; out_channels = 48;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 2; stride_ht = 2;
            break;
        case 85: // 1x1, out_ch 20, output 4 bytes off a 16-byte boundary
            in_wd = 6; in_ht = 6; in_channels = 16; out_channels = 20;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 86: // 1x1, in_ch 33, out_ch 24, output 1 byte off a 16-byte boundary
            in_wd = 6; in_ht = 6; in_channels = 33; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 87-90: the limits of the P4/S31 lanes-as-channels kernel. 3x3
         * on 3 channels, pad 1. */
        case 87: // 16x32 = 512 pixels on 32 channels: takes the kernel, and
                 // so does each 256-pixel half of the dual-core row split
            in_wd = 16; in_ht = 32; in_channels = 3; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 88: // 17x15 = 255 pixels, one under: takes the 16-pixel batch
            in_wd = 17; in_ht = 15; in_channels = 3; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 89: // 16x16 on 64 channels: takes the 16-pixel batch
            in_wd = 16; in_ht = 16; in_channels = 3; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 90: // 16x20 = 320 pixels take the kernel. With the dual-core
                 // row split, each half has 160 pixels and takes the
                 // 16-pixel batch in scratch sized for the kernel.
            in_wd = 16; in_ht = 20; in_channels = 3; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 91-95: the ESP32 MAC16 conv with its fused requant (activation
         * [-128, 127], |out_offset| <= 128). */
        case 91: // 3x3 pad 1, out_offset -128, in_offset 128, 8 channels
            in_wd = 10; in_ht = 10; in_channels = 8; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            input_offset = 128; out_offset = -128;
            activation_min = -128; activation_max = 127;
            break;
        case 92: // as 91 with stride 2 and in_offset 5
            in_wd = 11; in_ht = 11; in_channels = 8; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 2; stride_ht = 2;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 93: // 1x1, 32-sample rows, out_offset -128, in_offset 128
            in_wd = 6; in_ht = 6; in_channels = 32; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            input_offset = 128; out_offset = -128;
            activation_min = -128; activation_max = 127;
            break;
        case 94: // 3x3, out_offset 7, in_offset -3, 16 channels
            in_wd = 9; in_ht = 9; in_channels = 16; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            input_offset = -3; out_offset = 7;
            activation_min = -128; activation_max = 127;
            break;
        case 95: // 1x1, 128-sample rows, out_offset -128
            in_wd = 5; in_ht = 4; in_channels = 128; out_channels = 16;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 96: // 1x1, 4x4x8 input, explicit 4x5 output: the last output row
                 // is past the input, so it is bias only. ESP32 only: the
                 // generic 1x1 kernel of other targets reads past the input
                 // for such dims, which TFLite does not produce.
            in_wd = 4; in_ht = 4; in_channels = 8; out_channels = 8;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            force_out_wd = 4; force_out_ht = 5;
#if !CONFIG_IDF_TARGET_ESP32 || (CONFIG_NN_OPTIMIZED && !CONFIG_NN_ESP32_MAC16)
            TEST_SKIP("[%3d] ESP32 only\n", itr);
            continue;
#endif
            break;
        case 97: // 1x1, 256 channels, in_offset -128, every input and filter
                 // -128, bias 32767, shift -10: |in + offset| = 256 must not
                 // overflow the x256 filter
            in_wd = 2; in_ht = 2; in_channels = 256; out_channels = 8;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            input_offset = -128; out_offset = -128;
            activation_min = -128; activation_max = 127;
            break;
        case 98: // 1x1, 8-sample rows (len4 2), out_offset -128: the unrolled
                 // .rept loop of esp_nn_conv_rq256s_oc_esp32
        case 99: // as 98, 16-sample rows (len4 4)
        case 100: // as 98, 64-sample rows (len4 16)
            in_wd = 6; in_ht = 5; out_channels = 16;
            in_channels = itr == 98 ? 8 : itr == 99 ? 16 : 64;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        /* 101-102: no output or no input channels. The ESP32 getter returns 0
         * and the kernel runs the generic path. ESP32 MAC16 only: other
         * kernels do not take such shapes. */
        case 101: // 3x3 pad 1, 8 input channels, no output channels
        case 102: // 1x1, no input channels, 8 output channels (bias only)
            in_wd = 4; in_ht = 4;
            in_channels = itr == 101 ? 8 : 0;
            out_channels = itr == 101 ? 0 : 8;
            filter_ht = filter_wd = itr == 101 ? 3 : 1;
            pad_wd = pad_ht = itr == 101 ? 1 : 0;
            stride_wd = 1; stride_ht = 1;
#if !CONFIG_IDF_TARGET_ESP32 || (CONFIG_NN_OPTIMIZED && !CONFIG_NN_ESP32_MAC16)
            TEST_SKIP("[%3d] ESP32 only\n", itr);
            continue;
#endif
            break;
        /* 103-105: output channels that are not a multiple of 4. The RISC-V
         * generic kernel hands over from its groups of four to the remaining
         * one, two or three channels. */
        case 103: // 1x1, stride 2, 7 output channels (4 + 3)
            in_wd = 6; in_ht = 6; in_channels = 8; out_channels = 7;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        case 104: // 3x3, one input channel, 6 output channels (4 + 2)
            in_wd = 8; in_ht = 8; in_channels = 1; out_channels = 6;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 105: // 3x3 pad 1 (clipped windows), 5 output channels (4 + 1), bias == NULL
            in_wd = 7; in_ht = 7; in_channels = 3; out_channels = 5;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 106-107: P4/S31 1x1 with a filter larger than the L2 cache (128 KB
         * in the test app): each panel runs over all staged batches. */
        case 106: // 7x7, 140 KB filter: batches and a pixel tail on each half
            in_wd = 7; in_ht = 7; in_channels = 320; out_channels = 448;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 107: // 8x8, 144 KB filter: two full batches on each half, no tail
            in_wd = 8; in_ht = 8; in_channels = 256; out_channels = 576;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 108-110: 1x1 with channels outside the fast requant (dead channels
         * with a huge negative bias, a live channel with a long shift and
         * one with a multiplier past 0x7fff8000). On P4/S31 only their
         * 8-channel tiles leave the vector requant. */
        case 108: // in_ch 24, 40 outputs: dead channels in the first and last tile
            in_wd = 6; in_ht = 6; in_channels = 24; out_channels = 40;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 109: // in_ch 8 (the in_ch < 16 batch), 24 outputs, 25 pixels
            in_wd = 5; in_ht = 5; in_channels = 8; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 110: // 7x7, 140 KB filter (panel-major), a dead channel at 100
            in_wd = 7; in_ht = 7; in_channels = 320; out_channels = 448;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 111-112: P4/S31 3x3 no-pad conv on the im2col batch with a filter
         * larger than the L2 cache (128 KB in the test app): output
         * channels run in panels, the pixel tail as a partial batch. */
        case 111: // 13x13x128 to 11x11x160, 184 KB filter: tail of 9 pixels
            in_wd = 13; in_ht = 13; in_channels = 128; out_channels = 160;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 112: // 21x21x128 to 10x10x136 stride 2, 153 KB filter: tail of 4
            in_wd = 21; in_ht = 21; in_channels = 128; out_channels = 136;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        /* 113-114: P4/S31 1x1 tap groups of 16 (esp.vsmulas) with a tap
         * tail, filter rows at odd offsets */
        case 113: // in_ch 31: one group and 15 tail taps, 19 outputs
            in_wd = 7; in_ht = 5; in_channels = 31; out_channels = 19;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 114: // in_ch 49: three groups and 1 tail tap, 27 outputs
            in_wd = 6; in_ht = 6; in_channels = 49; out_channels = 27;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 115: // RGB stem, 3x3 stride 2, with two dead channels (huge
                 // negative bias, shift past the fast requant) and one live
                 // channel past the fast requant: on P4/S31 the short-row
                 // kernel writes the dead ones as constants and requantizes
                 // the live one in scalar. 65x33 gives 32x16 output pixels,
                 // so each half of a split over the rows has the kernel's
                 // minimum of 256.
            in_wd = 65; in_ht = 33; in_channels = 3; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        /* 116-118: P4/S31 long-run MAC (16+ tap groups) entered at the loop
         * slots that cases 70-71 and 106-112 leave out */
        case 116: // in_ch 272: 17 groups, 24 outputs
            in_wd = 5; in_ht = 4; in_channels = 272; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 117: // in_ch 307: 19 groups and 3 tail taps, 21 outputs
            in_wd = 6; in_ht = 3; in_channels = 307; out_channels = 21;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 118: // in_ch 336: 21 groups, 16 outputs
            in_wd = 4; in_ht = 5; in_channels = 336; out_channels = 16;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 119-122: P4/S31 3x3 im2col batch with windows of 256 taps or more
         * (the long-run MAC), entered at the loop slots that case 111 (in_ch
         * 128) leaves out */
        case 119: // in_ch 34: a 306-tap window, 19 groups
            in_wd = 7; in_ht = 6; in_channels = 34; out_channels = 24;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 120: // in_ch 36: a 324-tap window, 20 groups
            in_wd = 7; in_ht = 6; in_channels = 36; out_channels = 24;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 121: // in_ch 38: a 342-tap window, 21 groups
            in_wd = 7; in_ht = 6; in_channels = 38; out_channels = 24;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 122: // in_ch 31: a 279-tap window, 17 groups
            in_wd = 7; in_ht = 6; in_channels = 31; out_channels = 24;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 123-124: P4/S31 1x1 with a filter over one L1 panel (24 KB)
         * and under the L2: each panel runs over all staged batches */
        case 123: // 8x5, in_ch 200, 130 outputs (26 KB): 2 batches, a tail
            in_wd = 8; in_ht = 5; in_channels = 200; out_channels = 130;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 124: // 6x6, in_ch 576, 52 outputs: panels of 40 channels
            in_wd = 6; in_ht = 6; in_channels = 576; out_channels = 52;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 125-126: P4/S31 3x3 on the im2col batch: the vector requant with
         * channels outside it (dead channels, a long shift) */
        case 125: // no pad, 12x12x32 to 10x10x48: 6 full batches and a tail of 4
            in_wd = 12; in_ht = 12; in_channels = 32; out_channels = 48;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 126: // pad 1, 9x7x24 to 9x7x40: border batches, two marked tiles
            in_wd = 9; in_ht = 7; in_channels = 24; out_channels = 40;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 127-128: activation limits outside int16, as INT32_MIN and
         * INT32_MAX. P4/S31 must keep every channel off the vector requant,
         * which clamps in int16 lanes. */
        case 127: // 1x1, 6x6x32 to 40 outputs: two batches and a tail of 4
            in_wd = 6; in_ht = 6; in_channels = 32; out_channels = 40;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            activation_min = INT32_MIN; activation_max = INT32_MAX;
            break;
        case 128: // 3x3 im2col batch, no pad, 12x12x32 to 10x10x48
            in_wd = 12; in_ht = 12; in_channels = 32; out_channels = 48;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            activation_min = INT32_MIN; activation_max = INT32_MAX;
            break;
        /* 129-130: P4/S31 vector requant at the int16 limit of its rounding
         * term: shifts -19 and -20 with out_offset -128 and 127 */
        case 129: // 3x3 im2col batch, no pad, 10x10x32 to 8x8x16, out_offset -128
            in_wd = 10; in_ht = 10; in_channels = 32; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = -128; activation_min = -128; activation_max = 127;
            break;
        case 130: // 1x1, 8x8x64 to 24 outputs, out_offset 127
            in_wd = 8; in_ht = 8; in_channels = 64; out_channels = 24;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            out_offset = 127; activation_min = -128; activation_max = 127;
            break;
        case 131: // 7x5, in_ch 24, 40 outputs: on two cores a channel split
                  // (24 + 16 channels), as the row halves would lose a batch
            in_wd = 7; in_ht = 5; in_channels = 24; out_channels = 40;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 132: P4/S31 3x3 no-pad conv on the im2col batch: output rows
         * split across both cores */
        case 132: // no pad, stride 2, 19x19x16 to 9x9x32: 9 rows split 4 + 5
            in_wd = 19; in_ht = 19; in_channels = 16; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 2; stride_ht = 2;
            break;
        case 133: // pad 1, 9x7x256 to 9x7x64, 147 KB filter (tiled): 7 rows split 3 + 4
            in_wd = 9; in_ht = 7; in_channels = 256; out_channels = 64;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 134-135: P4/S31 1x1 splits whose worker stages its whole slice
         * (panel-major): the worker scratch must hold that staging */
        case 134: // 7x7x160 to 320: channel split, 160 channels each
            in_wd = 7; in_ht = 7; in_channels = 160; out_channels = 320;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 135: // 10x10x64 to 512: rows split 5 + 5
            in_wd = 10; in_ht = 10; in_channels = 64; out_channels = 512;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 136: // 3x3 no pad, 6x6x272 to 4x4x32: a 2448-tap window takes
                  // the direct path, its 4 rows split 2 + 2
            in_wd = 6; in_ht = 6; in_channels = 272; out_channels = 32;
            filter_ht = 3; filter_wd = 3; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 137-138: P4/S31 padded 3x3 im2col on small maps, rows split */
        case 137: // pad 1, 5x5x16 to 24: a 25-pixel map, halves of 10 and 15 pixels
            in_wd = 5; in_ht = 5; in_channels = 16; out_channels = 24;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        case 138: // pad 1, 4x4x320 to 16: a 2880-tap window never batches
            in_wd = 4; in_ht = 4; in_channels = 320; out_channels = 16;
            filter_ht = 3; filter_wd = 3; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 139-140: P4/S31 1x1 parts that the calling core runs on the
         * layer's scratch. They use more than the whole map would on one
         * core, and the getter must cover them. */
        case 139: // 8x8x528 to 48: the whole map stages per batch, the
                  // caller's 4-row half takes panel-major
            in_wd = 8; in_ht = 8; in_channels = 528; out_channels = 48;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 140: // 4x4x128 to 512: filter-major on one core, the channel
                  // split's caller half batches 16 pixels
            in_wd = 4; in_ht = 4; in_channels = 128; out_channels = 512;
            filter_ht = 1; filter_wd = 1; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        /* 141-142: the largest shapes that the scratch getters size as
         * using no scratch (the guard checks them on P4 and S31). */
        case 141: // no pad, 5x1 filter over 3 channels: a 15-value window
            in_wd = 9; in_ht = 6; in_channels = 3; out_channels = 12;
            filter_ht = 1; filter_wd = 5; pad_wd = 0; pad_ht = 0;
            stride_wd = 1; stride_ht = 1;
            break;
        case 142: // grouped, 5x3 filter over 3 channels per group: filter
                  // rows of 15 values, so the reference grouped loop runs
            in_wd = 8; in_ht = 7; in_channels = 6; out_channels = 8;
            groups = 2;
            filter_ht = 3; filter_wd = 5; pad_wd = 1; pad_ht = 1;
            stride_wd = 1; stride_ht = 1;
            break;
        default: // ch % 8 == 0
            in_wd = 8;
            in_ht = 8;
            in_channels = 16;
            out_channels = 16;
            filter_ht = 1;
            filter_wd = 1;
            pad_wd = 0;
            pad_ht = 0;
            stride_wd = 1;
            stride_ht = 1;
            break;
        }

        int8_t *filter_data_orig_save = NULL; /* for case 17 unaligned filter restore */

        /* prepare data */
        if (pad_wd) {
            out_wd = (in_wd + stride_wd - 1) / stride_wd;
        } else {
            out_wd = (in_wd + stride_wd - filter_wd) / stride_wd;
        }
        if (pad_ht) {
            out_ht = (in_ht + stride_ht - 1) / stride_ht;
        } else {
            out_ht = (in_ht + stride_ht - filter_ht) / stride_ht;
        }
        if (force_out_wd) {
            out_wd = force_out_wd;
        }
        if (force_out_ht) {
            out_ht = force_out_ht;
        }

        int in_size = in_wd * in_ht * in_channels;
        int filter_size = filter_wd * filter_ht * in_channels * out_channels;
        const bool misalign_filter = itr == 17 || itr == 53 || itr == 54;
        int filter_prefix = misalign_filter ? 5 : 0;
        int out_size = out_wd * out_ht * out_channels;

        input_orig = ESP_NN_TEST_ALLOC(in_size + 32); /* case 69 offsets it */
        out_c_orig = ESP_NN_TEST_ALLOC(out_size + 16);
        out_opt_orig = ESP_NN_TEST_ALLOC(out_size + 16);
        /* + 4: cases 84-85 have no filter, and a 0-byte alloc fails. */
        filter_data = ESP_NN_TEST_ALLOC(filter_size + filter_prefix + 4);
        bias = ESP_NN_TEST_ALLOC(128 + sizeof (int32_t) * out_channels);
        out_shift = ESP_NN_TEST_ALLOC(128 + sizeof (int32_t) * out_channels);
        out_mult = ESP_NN_TEST_ALLOC(128 + sizeof (int32_t) * out_channels);

        if (input_orig == NULL || filter_data == NULL ||
                out_c_orig == NULL || out_opt_orig == NULL ||
                bias == NULL || out_shift == NULL || out_mult == NULL) {
            TEST_SKIP("[%3d] alloc failed (in=%d filter=%d out=%d)\n",
                      itr, in_size, filter_size, out_size);
            goto conv_s8_cleanup;
        }

        int8_t *input = (int8_t *) (((uint32_t) input_orig + 15) & ~15);
        if (itr == 69) {
            input += 3;
        }
        int8_t *out_data_c = (int8_t *) (((uint32_t) out_c_orig + 15) & ~15);
        int8_t *out_data_opt = (int8_t *) (((uint32_t) out_opt_orig + 15) & ~15);
        if (itr == 85 || itr == 86) { /* the 16 spare bytes hold the offset */
            out_data_c += itr == 85 ? 4 : 1;
            out_data_opt += itr == 85 ? 4 : 1;
        }

        /* Generate input data between -128 -> +127 */
        for (int i = 0; i < in_size; ++i) {
            input[i] = rand() % 255 - 128;
        }

        /* Generate filter data between -128 -> +127 */
        for (int i = 0; i < filter_size + filter_prefix; ++i) {
            filter_data[i] = rand() % 256 - 128;
        }

        /* Case 17: deliberately misalign filter by 5 bytes to test alignment handling.
         * This reproduces the bug where ee.vld.l.64.ip ignores lower address bits. */
        filter_data_orig_save = filter_data;
        if (misalign_filter) {
            filter_data = filter_data + 5; /* misalign by 5 bytes (like YOLO's 0x3c05fe55) */
        }

        /* Generate bias data */
        for (int i = 0; i < out_channels; ++i) {
            bias[i] = (int32_t)rand() % UINT16_MAX + UINT8_MAX;
        }

        /* Shift and multiplier */
        for (int i = 0; i < out_channels; ++i) {
            out_shift[i] = -10 + rand() % 2;
            out_mult[i] = 0x7f67f4f8 + rand() % 50;
        }

        if (itr == 97) {
            memset(input, -128, in_size);
            memset(filter_data, -128, filter_size);
            for (int i = 0; i < out_channels; ++i) {
                bias[i] = 32767;
                out_shift[i] = -10;
            }
        }

        /* Case 17: use small out_shift to expose transpose cross-position contamination.
         * out_shift=-6 (÷64) won't mask an 8x error like -10 (÷1024) would. */
        if (itr == 17) {
            for (int i = 0; i < out_channels; ++i) {
                out_shift[i] = -6;
            }
        }

        /* Cases 72-73: some channels fall outside the fast requant (left
         * shift > 0, or right shift > 21), so one layer mixes fast and exact
         * channels. Case 72 keeps them in its last 128 channels: earlier OC
         * panels can still take ACCX, and the last one falls back. Their
         * mult and bias keep the outputs in range instead of saturating or
         * collapsing to out_offset. */
        if (itr == 72 || itr == 73) {
            const int first_mixed = itr == 72 ? 256 : 0;
            const int taps = filter_wd * filter_ht * in_channels;
            for (int i = first_mixed; i < out_channels; ++i) {
                if (i % 4 == 1) {
                    out_shift[i] = 1;
                    out_mult[i] = (taps > 1024 ? 1 << 19 : 1 << 20) + rand() % 1024;
                } else if (i % 4 == 3) {
                    out_shift[i] = -22 - (i / 4) % 2;
                    bias[i] = rand() % (1 << 30) - (1 << 29);
                }
            }
        }

        if (itr >= 103 && itr <= 105) { /* multipliers far enough apart to tell channels apart */
            for (int i = 0; i < out_channels; i++) {
                out_mult[i] = 0x40000000 + i * 0x08000000;
            }
        }

        /* Case 84: one shift outside the fast requant range */
        if (itr == 84) {
            out_shift[out_channels - 1] = -23;
        }

        /* Cases 108-110: dead channels (bias -2^30, shift -23 as in
         * MobileNetV2) and a live channel with a shift past -21 */
        if (itr == 108) {
            bias[2] = -1073741824; out_shift[2] = -23;
            bias[33] = -1073741824; out_shift[33] = -23;
            out_shift[17] = -22;
            out_mult[25] = 0x7fffffff;
        }
        if (itr == 109) {
            bias[9] = -1073741824; out_shift[9] = -23;
            out_shift[22] = -22;
        }
        if (itr == 110) {
            bias[100] = -1073741824; out_shift[100] = -23;
        }

        if (itr == 115) {
            bias[5] = -1073741824;
            out_shift[5] = -25;
            bias[20] = -1073741824;
            out_shift[20] = -23;
            /* Live, past the fast requant: the sums straddle a rounding
             * step, so the channel is not a constant. */
            bias[11] = 1 << 21;
            out_shift[11] = -22;
        }

        /* Case 131: a channel past the fast requant in the caller's half
         * of the channel split, so only that half takes the mixed path */
        if (itr == 131) {
            out_shift[29] = -22;
        }

        /* Cases 125-126: 3x3 channels outside the vector requant */
        if (itr == 125) {
            bias[5] = -1073741824; out_shift[5] = -23;
            out_shift[44] = -22;
        }
        if (itr == 126) {
            bias[0] = -1073741824; out_shift[0] = -23;
            out_mult[39] = 0x7fffffff;
        }

        /* Cases 129-130: shifts -19 and -20 keep the rounding term
         * (1 + 2 * out_offset) << (rs - 14) at the int16 limit. A bias of
         * 2^24 moves the outputs about 16 to 32 steps off out_offset, so they
         * stay inside the activation range. Half a step more puts the bias
         * on a rounding boundary, so the sums round both ways. */
        if (itr == 129 || itr == 130) {
            for (int i = 0; i < out_channels; ++i) {
                const int rs = 19 + (i & 1);
                out_shift[i] = -rs;
                out_mult[i] = 0x7ff00000 + rand() % 0x70000;
                bias[i] = (itr == 129 ? 1 : -1) * ((1 << 24) + (1 << (rs - 1)));
            }
        }

        /* Case 16: override ALL data with exact YOLO Op[8] values */
        if (itr == 16) {
            static const int8_t yolo_filter[] = {
                6,127,57,21,23,8,5,109,2,15,-1,-99,14,7,-67,-59,-12,40,-90,16,-1,-3,25,7,17,-16,14,24,-53,-2,-110,-10,
                -6,-5,5,5,55,3,2,-6,-4,-17,0,17,-10,7,-3,-13,56,-3,-13,-83,-1,-4,-49,6,-127,1,5,1,8,-10,7,-2,
                3,-1,-2,0,-29,-1,-5,-14,-2,-22,-1,-1,-9,1,-12,-18,-127,-1,-14,71,-1,0,-3,-2,-5,3,0,-4,0,-21,-1,-1,
                -13,-9,-20,-77,-2,-77,-20,59,127,-7,120,-51,-9,-47,50,45,11,8,17,8,112,-20,2,-50,-12,-34,-88,-14,-59,8,-29,2,
                -4,11,-32,-32,3,-4,5,-113,-11,2,-18,-13,-2,-7,127,8,8,7,2,6,-16,-3,1,-15,1,-5,-20,-2,13,1,24,3,
                -8,-7,1,-1,54,1,1,-1,7,-6,5,3,-4,-5,-2,11,-68,-3,-10,27,5,4,-61,4,-127,3,0,2,1,1,2,3,
                0,-2,0,2,11,2,-3,3,1,-61,1,-5,127,2,-2,-5,8,0,27,9,2,-2,4,1,2,-1,2,-2,0,101,0,0,
                1,2,-51,-1,6,-6,2,10,-7,-2,2,-19,2,-3,-115,127,12,12,6,1,0,-6,2,-22,5,-4,-18,3,1,-2,51,-2,
                -20,-21,-60,123,-4,127,-17,25,-80,-7,-95,-45,-7,11,49,51,14,0,-4,8,-73,-52,-5,-47,-11,-33,119,-21,-31,4,21,1,
                -1,4,-1,1,-2,1,-1,1,1,71,1,-3,-127,1,2,4,-1,3,46,1,2,-2,-7,-1,2,-2,1,0,-1,85,2,0,
                -2,-127,81,81,-5,71,18,22,80,14,83,58,14,-2,-14,36,6,29,-106,7,71,-46,-27,88,-19,-66,79,-13,77,7,66,-18,
                46,17,-9,-24,3,17,-22,-4,-9,-1,-36,15,-1,-49,11,-3,5,-29,2,2,0,64,-1,-19,4,12,-4,32,9,-5,-9,-127,
                -30,6,105,-67,-16,-61,-45,110,-56,-15,-50,-54,-18,-37,14,36,19,1,21,22,-66,-13,2,127,-4,-52,-60,-22,92,-6,45,-7,
                -14,12,18,13,5,10,12,29,6,-10,2,-29,-3,-28,-3,-15,-2,39,127,14,3,-43,13,6,1,-103,9,11,4,-10,-5,-27,
                -88,-35,-15,7,4,-6,64,-2,-48,-3,-18,-8,-3,-71,-8,0,7,63,12,3,-7,74,0,16,1,-67,-10,-78,-9,-7,5,127,
                -3,7,2,4,15,2,0,9,2,127,2,-16,74,2,3,-5,9,1,29,13,2,-5,-16,1,8,-4,3,2,-2,-122,-2,-1,
                8,-15,-2,3,11,-1,0,57,1,-7,2,19,-4,-2,-127,54,0,17,48,0,0,2,-2,-4,5,5,4,-5,-8,-7,-20,5,
                11,39,-91,-65,11,-67,3,4,-56,-4,-66,-3,-3,5,4,8,-3,6,28,-8,-51,11,15,-106,10,23,-73,9,-127,-3,-78,8,
                8,-3,1,0,-127,0,-7,-5,-2,-17,-2,0,5,-3,-7,-5,-3,11,-10,-3,-2,-2,3,1,70,-3,2,-7,2,-17,0,-1,
                5,-127,13,6,2,3,12,25,0,-3,-2,-45,0,-6,4,-6,9,-11,-19,6,0,4,-14,9,2,25,3,0,3,5,-5,3,
                -9,36,18,-4,-4,2,-19,-101,0,10,-9,-127,-4,-5,-37,82,-1,-20,6,-13,-2,-1,4,4,1,-11,3,-10,-27,5,-45,-3,
                -6,-13,6,-3,4,-1,-5,5,2,-4,-2,-5,-1,-16,-5,-1,0,-1,0,-1,-15,-127,-3,-2,0,23,-3,0,-1,2,0,16,
                3,45,17,24,8,27,-5,42,25,-9,21,-47,-14,18,27,23,-4,-15,127,19,24,14,19,21,-2,39,23,9,14,-7,15,15,
                -127,-30,2,-10,3,-5,71,11,-16,0,-15,-18,3,-3,14,6,-1,73,-3,-1,-12,27,-2,-2,0,8,-7,-108,9,3,-6,8,
                63,-47,0,-37,11,-20,-48,6,-19,-1,-18,13,-3,76,-18,15,3,-48,16,2,-4,-34,-6,3,7,-127,-7,58,1,-3,-23,108,
                102,-1,0,3,11,1,-127,-7,-4,0,-2,-8,-13,-6,-6,-22,5,115,18,7,-1,-6,-4,3,-5,10,-1,-88,0,4,-1,7,
                127,-5,12,-6,10,-13,-89,16,-20,1,-24,-12,-6,4,-4,-15,-3,-110,3,-6,-17,89,-10,9,13,-80,-18,105,-3,-4,3,-85,
                2,7,2,-1,-25,-2,-5,-5,0,-25,-1,-6,-5,0,-14,-24,74,0,-13,-127,-1,0,-1,-1,-4,0,-1,-4,-2,-19,-8,1,
                -84,-1,-6,-2,-19,-4,105,-3,-2,8,-2,-32,2,-3,2,-21,1,-127,-10,5,-3,8,0,2,-5,-8,-4,85,1,10,4,2,
                19,-15,0,1,95,2,-15,-2,0,-56,-3,-4,-24,-5,-2,3,-16,-6,-37,-6,-3,1,127,-1,-119,4,2,-13,0,-41,3,3,
                -10,-29,-13,-4,5,-9,-7,71,-6,7,-3,113,-2,0,51,-127,-10,-11,26,-3,-4,-1,0,-23,1,5,-7,-9,-20,8,-2,7,
                -66,-1,-1,-10,3,-31,43,9,-18,-9,-2,-22,-2,75,22,-1,5,39,-14,4,-5,-62,-2,3,-1,69,-19,-61,-17,-2,-8,-127
            };
            static const int8_t yolo_input[] = {
                -127,-65,-96,-127,-124,-100,-122,-127,-93,-122,-127,-127,-114,-91,-126,-105,
                -127,-127,-128,-118,-102,-127,-127,-93,-127,-126,-127,-103,-127,-124,-127,-127,
                -126,-63,-128,-128,-127,-127,-122,-118,-127,-126,-128,-114,-112,-122,-120,-122,
                -114,-127,-127,-114,-126,-118,-127,-127,-127,-124,-128,-100,-128,-124,-127,-107,
                -126,-63,-128,-128,-128,-126,-120,-118,-124,-126,-128,-112,-112,-122,-120,-122,
                -114,-127,-127,-114,-128,-120,-127,-124,-127,-124,-127,-98,-128,-124,-127,-105,
                -127,-62,-127,-127,-127,-128,-118,-114,-128,-126,-126,-112,-112,-124,-122,-124,
                -114,-127,-127,-114,-127,-120,-127,-128,-127,-122,-128,-100,-128,-124,-128,-105,
                -126,-63,-128,-127,-127,-128,-120,-116,-128,-124,-128,-112,-114,-122,-120,-124,
                -114,-127,-127,-112,-126,-118,-127,-127,-127,-124,-127,-98,-128,-124,-128,-105,
                -127,-63,-128,-128,-127,-128,-120,-114,-127,-124,-120,-112,-114,-122,-122,-124,
                -114,-127,-127,-114,-127,-120,-127,-127,-127,-124,-127,-98,-124,-124,-128,-107,
                -128,-67,-127,-126,-127,-127,-118,-112,-127,-124,-122,-111,-114,-128,-118,-127,
                -114,-127,-127,-114,-128,-118,-127,-127,-127,-122,-127,-102,-127,-124,-128,-102,
                -126,-69,-128,-128,-127,-127,-120,-112,-127,-124,-118,-111,-114,-124,-124,-126,
                -112,-127,-127,-116,-128,-120,-127,-127,-127,-124,-126,-105,-128,-124,-122,-107
            };
            static const int32_t yolo_bias[] = {
                2420,1649,1302,1816,-446,1562,685,32,2503,-74,3143,463,1507,1883,-932,525,
                1205,162,540,1680,1846,388,338,274,-433,502,817,1021,812,1371,-30,1525
            };
            static const int32_t yolo_shifts[] = {
                -8,-7,-6,-8,-6,-7,-8,-7,-8,-7,-9,-6,-8,-8,-7,-8,-8,-8,-7,-7,-7,-6,-8,-7,-7,-8,-8,-7,-8,-8,-8,-7
            };
            static const int32_t yolo_mults[] = {
                0x52a119c9,0x53a7fce0,0x4430a104,0x5afd73fd,0x4a9394b6,0x5e2b6940,0x7c02c5c9,0x509cb64d,
                0x5941a055,0x5d50f6be,0x60b9e0ad,0x41e9ef39,0x67d9347b,0x6b36dcc7,0x5406c784,0x70ae9dd9,
                0x6a183a7f,0x78f48e0e,0x53e7df22,0x63cc6072,0x448b1623,0x4cd5d08c,0x6175e8be,0x5cd03362,
                0x4de1312d,0x6c5bd16d,0x6e89094f,0x64a1947e,0x78e1060e,0x63d8179b,0x791c8d51,0x532420c2
            };
            memcpy(input, yolo_input, sizeof(yolo_input));
            memcpy(filter_data, yolo_filter, sizeof(yolo_filter));
            memcpy(bias, yolo_bias, sizeof(yolo_bias));
            memcpy(out_shift, yolo_shifts, sizeof(yolo_shifts));
            memcpy(out_mult, yolo_mults, sizeof(yolo_mults));
        }

        data_dims_t input_dims = {.width = in_wd, .height = in_ht, .channels = in_channels, 1};
        data_dims_t output_dims = {.width = out_wd, .height = out_ht, .channels = out_channels, 1};
        data_dims_t filter_dims = {.width = filter_wd, .height = filter_ht,
                                   .channels = (uint16_t)(in_channels / groups), 1};
        conv_params_t conv_params = {.in_offset = input_offset, .out_offset = out_offset,
                                    .stride = {stride_wd, stride_ht}, .padding = {pad_wd, pad_ht},
                                    .dilation = {0, 0}, .activation = {activation_min, activation_max}};
        quant_data_t quant_data = {.shift = out_shift, .mult = out_mult};
        const int32_t *test_bias = (itr == 25 || itr == 105) ? NULL : bias;

        int scratch_buf_size = esp_nn_get_conv_scratch_size(&input_dims, &filter_dims,
                                                            &output_dims, &conv_params);
        if ((itr == 101 || itr == 102) && scratch_buf_size != 0) {
            TEST_FAIL("[%3d] scratch %d bytes for a conv without channels\n",
                      itr, scratch_buf_size);
            goto conv_s8_cleanup;
        }
        if (scratch_buf_size > 0) {
            /* Case 60: the scratch pointer is not 16-byte aligned. */
            const int scratch_misalign = itr == 60 ? 4 : 0;
            scratch_buf = ESP_NN_TEST_ALLOC(scratch_buf_size + 48 + scratch_misalign +
                                            SCRATCH_GUARD_SZ);
            if (scratch_buf == NULL) {
                TEST_SKIP("[%3d] scratch_buf alloc failed size %d\n",
                          itr, scratch_buf_size);
                goto conv_s8_cleanup;
            }
            int align_sz = 16 - (((int32_t) scratch_buf) & 0xf);
            int8_t *scratch_start;
            if (itr == 59) {
                /* Scratch 2 bytes past a 16-byte boundary, guarded in front. */
                scratch_front = (int8_t *) scratch_buf + align_sz;
                memset(scratch_front, 0xA5, 18);
                scratch_start = scratch_front + 18;
            } else {
                scratch_start = (int8_t *) scratch_buf + align_sz + scratch_misalign;
            }
            esp_nn_set_conv_scratch_buf(scratch_start);
            /* Guard right at the reported size: a kernel that writes past
             * it fails here, not only when it reaches the heap. */
            scratch_guard = scratch_start + scratch_buf_size;
            memset(scratch_guard, SCRATCH_GUARD_BYTE, SCRATCH_GUARD_SZ);
        }
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
        /* 27/28: batched tail; 31: OC-panel driver, both with a preferred buffer. */
        if (itr == 27 || itr == 28 || itr == 31) {
            preferred_scratch_buf = ESP_NN_TEST_ALLOC(scratch_buf_size + 32);
            if (preferred_scratch_buf == NULL) {
                TEST_SKIP("[%3d] preferred scratch allocation failed\n", itr);
                goto conv_s8_cleanup;
            }
            uint8_t *preferred_aligned = (uint8_t *)
                    (((uintptr_t)preferred_scratch_buf + 15) & ~(uintptr_t)15);
            esp_nn_set_conv_preferred_scratch_buf_esp32s3(
                    preferred_aligned + (itr == 28), scratch_buf_size);
        }
#endif

        /* Different fill per output, so unwritten bytes show as mismatches */
        memset(out_data_c, 0x11, out_size);
        memset(out_data_opt, 0x5a, out_size);

#if ESP_NN_DUAL_CORE_SUPPORTED
        /* Cases 131-140 split across both cores. Restart the worker so it
         * has no scratch yet: a request smaller than the worker's use then
         * overruns its buffer, instead of reusing a larger one. */
        bool split_expected = false;
        uint32_t worker_jobs = 0;
        if (itr >= 131 && itr <= 140 && esp_nn_dual_core_active() &&
                !esp_nn_test_worker_shared) {
            esp_nn_test_note_worker_stack();
            esp_nn_dual_core_disable();
            esp_nn_dual_core_enable();
            if (!esp_nn_dual_core_active()) {
                TEST_FAIL("[%3d] the dual-core worker did not restart\n", itr);
                goto conv_s8_cleanup;
            }
#if CONFIG_IDF_TARGET_ESP32P4
            split_expected = true;
#endif
        }
#endif

        /* enable profiler */
        profile_c_start();

        /* C function */
        esp_nn_conv_s8_ansi(&input_dims, input, &filter_dims, filter_data,
                            test_bias, &output_dims, out_data_c, &conv_params, &quant_data);

        profile_c_end();
        profile_opt_start();
#if ESP_NN_DUAL_CORE_SUPPORTED
        /* profile_opt_start() runs a job on the worker too: count from here. */
        worker_jobs = esp_nn_test_worker_jobs;
#endif

        /* Optimized function */
        esp_nn_conv_s8(&input_dims, input, &filter_dims, filter_data,
                       test_bias, &output_dims, out_data_opt, &conv_params, &quant_data);

        /* disable profiler */
        profile_opt_end();

#if ESP_NN_DUAL_CORE_SUPPORTED
        /* A dual-core worker that writes past its scratch shows up here,
         * not at a later free. */
        if (itr >= 131 && !heap_caps_check_integrity_all(true)) {
            TEST_FAIL("[%3d] heap corrupted\n", itr);
            goto conv_s8_cleanup;
        }
        /* The one-core path gives the same bytes: check that it split. */
        if (split_expected && esp_nn_test_worker_jobs == worker_jobs) {
            TEST_FAIL("[%3d] no job ran on the dual-core worker\n", itr);
            goto conv_s8_cleanup;
        }
#endif

        for (int i = 0; scratch_front && i < 18; i++) {
            if (scratch_front[i] != (int8_t) 0xA5) {
                TEST_FAIL("[%3d] scratch underrun: wrote %d bytes before the"
                          " scratch pointer\n", itr, 18 - i);
                goto conv_s8_cleanup;
            }
        }

        /* Scan the whole guard: the extent, not just the first hit. */
        int scratch_overflow = 0;
        for (int i = 0; scratch_guard && i < SCRATCH_GUARD_SZ; i++) {
            if (scratch_guard[i] != (int8_t) SCRATCH_GUARD_BYTE) {
                scratch_overflow = i + 1;
            }
        }
        if (scratch_overflow) {
            TEST_FAIL("[%3d] scratch overflow: wrote at least %d bytes past"
                      " reported size %d [out: (%3d,%3d,%3d), filter: (%d, %d,%3d)]\n",
                      itr, scratch_overflow, scratch_buf_size, out_wd, out_ht,
                      out_channels, filter_wd, filter_ht, in_channels);
            goto conv_s8_cleanup;
        }

        bool ret = CHECK_EQUAL(out_data_c, out_data_opt, out_size);
        if (ret == false) {
            TEST_FAIL("[%3d] failed [pad: (%d, %d), stride: (%d, %d)"
                      " out: (%3d,%3d,%3d), filter: (%d, %d,%3d)]\n",
                      itr, pad_wd, pad_ht, stride_wd, stride_ht, out_wd, out_ht,
                      out_channels, filter_wd, filter_ht, in_channels);
            goto conv_s8_cleanup;
        }
        TEST_PASS("[%3d] passed [pad: (%d, %d), stride: (%d, %d)"
                  " out: (%3d,%3d,%3d), filter: (%d, %d,%3d)]\n",
                  itr, pad_wd, pad_ht, stride_wd, stride_ht, out_wd, out_ht,
                  out_channels, filter_wd, filter_ht, in_channels);

    conv_s8_cleanup:
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
        esp_nn_set_conv_preferred_scratch_buf_esp32s3(NULL, 0);
#endif
        /* Restore original filter pointer (may have been offset for alignment test) */
        filter_data = filter_data_orig_save;
        if (input_orig) {
            free(input_orig);
            input_orig = NULL;
        }
        if (filter_data) {
            free(filter_data);
            filter_data = NULL;
        }
        if (out_c_orig) {
            free(out_c_orig);
            out_c_orig = NULL;
        }
        if (out_opt_orig) {
            free(out_opt_orig);
            out_opt_orig = NULL;
        }
        if (bias) {
            free(bias);
            bias = NULL;
        }
        if (out_shift) {
            free(out_shift);
            out_shift = NULL;
        }
        if (out_mult) {
            free(out_mult);
            out_mult = NULL;
        }
        if (scratch_buf) {
            free(scratch_buf);
            scratch_buf = NULL;
        }
        if (preferred_scratch_buf) {
            free(preferred_scratch_buf);
            preferred_scratch_buf = NULL;
        }
        esp_nn_set_conv_scratch_buf(NULL);
    }
    run_conv_gate_cases();
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_NN_OPTIMIZED
    run_conv_no_scratch_cases();
#endif
#if ESP_NN_DUAL_CORE_SUPPORTED
    /* The split cases grow the worker scratch, which stays in internal RAM
     * until the worker stops. Restart the worker so later suites do not run
     * with that scratch held. */
    if (esp_nn_dual_core_active() && !esp_nn_test_worker_shared) {
        esp_nn_test_note_worker_stack();
        esp_nn_dual_core_disable();
        esp_nn_dual_core_enable();
    }
#endif
}
