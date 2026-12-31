/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Bit-exact checks for the dual-core softmax split.
 *
 * The worker-off call and the worker-on call are compared with each other
 * and with the ANSI reference. A row of 512 or more equal values comes out
 * as -128 on every path. Cases that the gate sends to the worker fail if
 * the worker slice counter does not advance.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <inttypes.h>

#include <esp_nn.h>
#include <esp_nn_multicore.h>
#include "softmax_dispatch.h"
#include "test_utils.h"
#include "esp_heap_caps.h"

#if ESP_NN_DUAL_CORE_SUPPORTED && \
    (!defined(ESP_NN_TEST_SOFTMAX_WORKER_COUNTER) || \
     !ESP_NN_TEST_SOFTMAX_WORKER_COUNTER)
#error "dual-core softmax tests require ESP_NN_TEST_SOFTMAX_WORKER_COUNTER"
#endif

#define SM_MULT     (1 << 30)
#define SM_SHIFT    23
#define SM_DIFF_MIN -248
#define GUARD       16

#if ESP_NN_DUAL_CORE_SUPPORTED

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

static uint32_t sm_rng;

static uint32_t sm_next(void)
{
    uint32_t x = sm_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    sm_rng = x ? x : 0xA5A5A5A5;
    return sm_rng;
}

static void sm_fill(int8_t *in, int n, int pattern)
{
    if (pattern == 0) {
        for (int i = 0; i < n; i++) {
            in[i] = (int8_t) (sm_next() >> 24);
        }
    } else if (pattern == 1) {
        memset(in, 0, (size_t) n);
    } else if (pattern == 2) {
        memset(in, 0x80, (size_t) n);
    } else if (pattern == 3) {
        memset(in, 0x7f, (size_t) n);
    } else if (pattern == 4) {
        for (int i = 0; i < n; i++) {
            in[i] = (int8_t) -((sm_next() & 63) + 20);
        }
        if (n > 0) {
            in[n - 1] = 127;
        }
    } else {
        for (int i = 0; i < n; i++) {
            in[i] = (int8_t) ((i & 1) ? 0 : 1);
        }
    }
}

static int sm_mismatch(const int8_t *a, const int8_t *b, int n)
{
    for (int i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return i;
        }
    }
    return -1;
}

static int sm_guards_ok(const int8_t *base, int n)
{
    for (int i = 0; i < GUARD; i++) {
        if (base[i] != (int8_t) 0x5A || base[GUARD + n + i] != (int8_t) 0xA5) {
            return 0;
        }
    }
    return 1;
}

static void sm_paint_guards(int8_t *base, int n)
{
    memset(base, 0x5A, GUARD);
    memset(base + GUARD + n, 0xA5, GUARD);
}

/* Place `n` tensor bytes at a 16-byte-aligned address plus align_off.
 * The guard bytes sit immediately in front of and behind the tensor.
 * Returns the tensor pointer, or NULL when the allocation cannot be
 * placed at that alignment. */
static int8_t *sm_place(int8_t *raw, int bytes, int n, int align_off, int8_t **guard_base)
{
    const uintptr_t aligned = ((uintptr_t) raw + GUARD + 15u) & ~(uintptr_t) 15u;
    int8_t *data = (int8_t *) aligned + align_off;
    int8_t *guard = data - GUARD;

    if (guard < raw || data + n + GUARD > raw + bytes) {
        return NULL;
    }
    if (((uintptr_t) data & 15u) != (unsigned) align_off) {
        return NULL;
    }
    *guard_base = guard;
    return data;
}

#endif /* ESP_NN_DUAL_CORE_SUPPORTED */

/* Compare ANSI, the worker-off call, and the worker-on call. Returns 0 on success.
 * require_dual fails the case when the production gate would keep it on one core.
 * require_align is 1 for 32x64+1 and 2 for 31x65. */
static int sm_check_case(const char *name, int height, int width, int align_off,
                          int pattern, int32_t mult, int32_t shift, int32_t diff_min,
                          int psram, int require_dual, int require_align)
{
#if !ESP_NN_DUAL_CORE_SUPPORTED
    (void) name;
    (void) height;
    (void) width;
    (void) align_off;
    (void) pattern;
    (void) mult;
    (void) shift;
    (void) diff_min;
    (void) psram;
    (void) require_dual;
    (void) require_align;
    return 0;
#else
    const int n = height * width;
    const int bytes = n + align_off + 2 * GUARD + 32;
    const uint32_t caps = psram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
                                : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *in_raw = heap_caps_malloc(bytes, caps);
    int8_t *ansi_raw = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *off_raw = heap_caps_malloc(bytes, caps);
    int8_t *on_raw = heap_caps_malloc(bytes, caps);
    void *scratch = heap_caps_aligned_alloc(16, ESP_NN_SOFTMAX_SCRATCH_BYTES,
                                            MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int8_t *in_guard = NULL;
    int8_t *ansi_guard = NULL;
    int8_t *off_guard = NULL;
    int8_t *on_guard = NULL;
    int8_t *in = in_raw ? sm_place(in_raw, bytes, n, align_off, &in_guard) : NULL;
    int8_t *ansi = ansi_raw ? sm_place(ansi_raw, bytes, n, align_off, &ansi_guard) : NULL;
    int8_t *off = off_raw ? sm_place(off_raw, bytes, n, align_off, &off_guard) : NULL;
    int8_t *on = on_raw ? sm_place(on_raw, bytes, n, align_off, &on_guard) : NULL;
    if (!in || !ansi || !off || !on || !scratch) {
        heap_caps_free(in_raw);
        heap_caps_free(ansi_raw);
        heap_caps_free(off_raw);
        heap_caps_free(on_raw);
        heap_caps_free(scratch);
        TEST_SKIP("softmax dual %s alloc failed\n", name);
        return 0;
    }

    const int split = height / 2;
    const unsigned in_align = (unsigned) ((uintptr_t) in & 15u);
    const unsigned worker_align =
        (unsigned) (((uintptr_t) in + (size_t) split * (size_t) width) & 15u);
    const int expect_split = esp_nn_softmax_want_dual(height, width);
    if (require_dual && !expect_split) {
        TEST_FAIL("softmax dual %s: shape is below the dual-core gate\n", name);
        heap_caps_free(in_raw);
        heap_caps_free(ansi_raw);
        heap_caps_free(off_raw);
        heap_caps_free(on_raw);
        heap_caps_free(scratch);
        return 1;
    }
    /* 32x64 + 1: both cores see rows at 1 mod 16. 31x65: worker row 15 is 975 bytes in. */
    if ((require_align == 1 &&
            !(height == 32 && width == 64 && split == 16 && in_align == 1 && worker_align == 1)) ||
            (require_align == 2 &&
             !(height == 31 && width == 65 && split == 15 && in_align == 0 && worker_align == 15))) {
        TEST_FAIL("softmax dual %s alignment in=%u worker=%u split=%d\n",
                  name, in_align, worker_align, split);
        heap_caps_free(in_raw);
        heap_caps_free(ansi_raw);
        heap_caps_free(off_raw);
        heap_caps_free(on_raw);
        heap_caps_free(scratch);
        return 1;
    }

    sm_paint_guards(in_guard, n);
    sm_paint_guards(ansi_guard, n);
    sm_paint_guards(off_guard, n);
    sm_paint_guards(on_guard, n);
    sm_fill(in, n, pattern);

    esp_nn_set_softmax_scratch_buf(scratch);
    esp_nn_softmax_s8_ansi(in, height, width, mult, shift, diff_min, ansi);

    const uint32_t slices_before_off = esp_nn_softmax_worker_slices;
    esp_nn_dual_core_disable();
    esp_nn_softmax_s8(in, height, width, mult, shift, diff_min, off);
    if (esp_nn_softmax_worker_slices != slices_before_off) {
        TEST_FAIL("softmax dual %s: worker ran a row while disabled\n", name);
        heap_caps_free(in_raw);
        heap_caps_free(ansi_raw);
        heap_caps_free(off_raw);
        heap_caps_free(on_raw);
        heap_caps_free(scratch);
        return 1;
    }
    esp_nn_dual_core_enable();
    if (!esp_nn_dual_core_active()) {
        TEST_FAIL("softmax dual %s: worker did not restart\n", name);
        heap_caps_free(in_raw);
        heap_caps_free(ansi_raw);
        heap_caps_free(off_raw);
        heap_caps_free(on_raw);
        heap_caps_free(scratch);
        return 1;
    }
    const uint32_t slices_before_on = esp_nn_softmax_worker_slices;
    esp_nn_softmax_s8(in, height, width, mult, shift, diff_min, on);
    const uint32_t slices_after_on = esp_nn_softmax_worker_slices;
    const int worker_ran = slices_after_on != slices_before_on;

    const int guards = sm_guards_ok(in_guard, n) && sm_guards_ok(ansi_guard, n) &&
                       sm_guards_ok(off_guard, n) && sm_guards_ok(on_guard, n);
    const int both = sm_mismatch(off, on, n);
    const int sa = sm_mismatch(off, ansi, n);
    /* A row of 512 or more equal values is entirely -128. The old shift
     * produced 127. off matches ansi and the worker when the checks above pass. */
    int wide_bad = -1;
    if (pattern == 1 && width >= 512 &&
            mult == SM_MULT && shift == SM_SHIFT && diff_min == SM_DIFF_MIN) {
        for (int i = 0; i < n; i++) {
            if (off[i] != (int8_t) -128) {
                wide_bad = i;
                break;
            }
        }
    }
    int rc = 0;
    if (!guards || both >= 0) {
        TEST_FAIL("softmax dual %s mismatch guards=%d off_vs_on=%d in_align=%u worker_align=%u\n",
                  name, guards, both, in_align, worker_align);
        rc = 1;
    } else if (sa >= 0) {
        TEST_FAIL("softmax dual %s worker-off disagrees with ANSI at %d (out %d ansi %d)\n",
                  name, sa, off[sa], ansi[sa]);
        rc = 1;
    } else if (wide_bad >= 0) {
        TEST_FAIL("softmax dual %s wide equal row at %d is %d, expected -128\n",
                  name, wide_bad, off[wide_bad]);
        rc = 1;
    } else if (expect_split && !worker_ran) {
        TEST_FAIL("softmax dual %s: worker did not run a row\n", name);
        rc = 1;
    } else if (!expect_split && worker_ran) {
        TEST_FAIL("softmax dual %s: worker ran a row below the gate\n", name);
        rc = 1;
    } else if (require_dual) {
        TEST_PASS("softmax dual %s passed split=1 in_align=%u worker_align=%u split_row=%d guards=1\n",
                  name, in_align, worker_align, split);
    } else {
        TEST_PASS("softmax dual %s passed split=%d\n", name, expect_split);
    }

    heap_caps_free(in_raw);
    heap_caps_free(ansi_raw);
    heap_caps_free(off_raw);
    heap_caps_free(on_raw);
    heap_caps_free(scratch);
    return rc;
#endif
}

void esp_nn_softmax_dual_core_s8_test(void)
{
#if !ESP_NN_DUAL_CORE_SUPPORTED
    TEST_SKIP("softmax dual-core test needs the dual-core worker\n");
    return;
#else
    if (!esp_nn_dual_core_active()) {
        TEST_SKIP("softmax dual: worker is not active\n");
        return;
    }

    /* The worker's lowest free stack over the suites so far. The cases
     * below disable() and start a new worker, which resets the mark. */
#ifdef CONFIG_NN_DUAL_CORE_WORKER_STACK_SIZE
    TaskHandle_t worker = xTaskGetHandle("esp_nn_worker");
    if (worker != NULL) {
        printf("WORKER_STACK: min_free=%u of %u bytes\n",
               (unsigned) uxTaskGetStackHighWaterMark(worker),
               (unsigned) CONFIG_NN_DUAL_CORE_WORKER_STACK_SIZE);
    }
#endif

    if (esp_nn_get_softmax_scratch_size(8, 8) != ESP_NN_SOFTMAX_SCRATCH_BYTES ||
            esp_nn_get_softmax_scratch_size(1000, 64) != ESP_NN_SOFTMAX_SCRATCH_BYTES) {
        TEST_FAIL("softmax scratch size changed: %" PRIi32 "\n",
                  esp_nn_get_softmax_scratch_size(8, 8));
    } else {
        TEST_PASS("softmax scratch size unchanged (%d bytes)\n", ESP_NN_SOFTMAX_SCRATCH_BYTES);
    }
    if (sizeof(esp_nn_softmax_slice_t) > 64) {
        TEST_FAIL("softmax dual-core job is %u bytes\n",
                  (unsigned) sizeof(esp_nn_softmax_slice_t));
    } else {
        TEST_PASS("softmax dual-core job is %u bytes\n",
                  (unsigned) sizeof(esp_nn_softmax_slice_t));
    }

    sm_rng = 0xC0FFEE01;
    const struct {
        const char *name;
        int h, w, off, pattern;
    } cases[] = {
        { "2x8", 2, 8, 0, 0 },
        { "2x16", 2, 16, 0, 0 },
        { "2x17", 2, 17, 0, 0 },
        { "3x15", 3, 15, 0, 0 },
        { "3x16", 3, 16, 0, 0 },
        { "4x36", 4, 36, 0, 0 },
        { "7x64", 7, 64, 0, 0 },
        { "8x65", 8, 65, 0, 0 },
        { "15x127", 15, 127, 0, 0 },
        { "16x128", 16, 128, 0, 0 },
        { "31x33", 31, 33, 0, 0 },
        { "32x256", 32, 256, 0, 0 },
        { "1x128", 1, 128, 0, 0 },
        { "1x1000", 1, 1000, 0, 0 },
        { "equal-16x64", 16, 64, 0, 1 },
        { "min-16x64", 16, 64, 0, 2 },
        { "max-16x64", 16, 64, 0, 3 },
        { "peak-16x64", 16, 64, 0, 4 },
        { "uniform-16x64", 16, 64, 0, 5 },
        { "unalign1-16x64", 16, 64, 1, 0 },
        { "unalign15-16x64", 16, 64, 15, 0 },
        { "wide-equal-2x512", 2, 512, 0, 1 },
        { "wide-equal-1x1000", 1, 1000, 0, 1 },
        { "wide-equal-4x512", 4, 512, 0, 1 },
        { "wide-equal-2x4096", 2, 4096, 0, 1 },
        { "wide-random-2x4096", 2, 4096, 0, 0 },
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        sm_check_case(cases[i].name, cases[i].h, cases[i].w, cases[i].off,
                      cases[i].pattern, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 0, 0, 0);
    }

    /* Over both gates. 32x64 is 16-byte aligned, then offset by 1, so every
     * row on both cores is unaligned and the S3 find-max stays scalar.
     * 31x65 keeps the base aligned. The worker starts at row 15 (975 bytes,
     * 15 mod 16) and the cores own 15 and 16 rows. */
    sm_check_case("unalign1-32x64", 32, 64, 1, 0, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 0, 1, 1);
    sm_check_case("worker15-31x65", 31, 65, 0, 0, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 0, 1, 2);

    const struct { int32_t mult, shift, diff_min; } quants[] = {
        { 1 << 30, 19, -3968 },
        { 1717986918, 23, -248 },
        { INT32_MAX / 2, 7, -128 },
        { 1 << 30, 31, 0 },
        { INT32_MAX, 10, -128 },
        { 1 << 30, 23, 0 },
        { 1 << 30, 23, -32 },
    };
    char qname[32];
    for (unsigned i = 0; i < sizeof(quants) / sizeof(quants[0]); i++) {
        snprintf(qname, sizeof(qname), "quant%u", i);
        sm_check_case(qname, 16, 64, 0, 0, quants[i].mult, quants[i].shift,
                      quants[i].diff_min, 0, 1, 0);
    }

    /* Verify numerical agreement across changing quantization parameters. */
    sm_rng = 0x12345678;
    for (int i = 0; i < 20; i++) {
        const unsigned q = (unsigned) i % (sizeof(quants) / sizeof(quants[0]));
        snprintf(qname, sizeof(qname), "requant%d", i);
        sm_check_case(qname, 16, 64, 0, 0, quants[q].mult, quants[q].shift,
                      quants[q].diff_min, 0, 1, 0);
    }

    /* Missing scratch falls back to ANSI inside the optimized entry. */
    {
        const int n = 8 * 32;
        int8_t *in = calloc((size_t) n, 1);
        int8_t *a = calloc((size_t) n, 1);
        int8_t *b = calloc((size_t) n, 1);
        if (in && a && b) {
            sm_fill(in, n, 0);
            esp_nn_set_softmax_scratch_buf(NULL);
            esp_nn_softmax_s8_ansi(in, 8, 32, SM_MULT, SM_SHIFT, SM_DIFF_MIN, a);
            esp_nn_softmax_s8(in, 8, 32, SM_MULT, SM_SHIFT, SM_DIFF_MIN, b);
            if (sm_mismatch(a, b, n) < 0) {
                TEST_PASS("softmax dual missing-scratch fallback passed\n");
            } else {
                TEST_FAIL("softmax dual missing-scratch fallback mismatch\n");
            }
        } else {
            TEST_SKIP("softmax dual missing-scratch alloc failed\n");
        }
        free(in);
        free(a);
        free(b);
    }

    if (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) > 0) {
        sm_check_case("psram-16x128", 16, 128, 0, 0, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 1, 0, 0);
        sm_check_case("psram-16x64-unalign", 16, 64, 1, 0, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 1, 0, 0);
    } else {
        TEST_SKIP("softmax dual PSRAM cases: no PSRAM\n");
    }

    /* Repeated dual-core-eligible calls with varying input alignment
     * to exercise worker synchronization. */
    sm_rng = 0x51A7;
    for (int i = 0; i < 30; i++) {
        snprintf(qname, sizeof(qname), "stress%d", i);
        if (sm_check_case(qname, 12, 96, i & 7, 0, SM_MULT, SM_SHIFT, SM_DIFF_MIN, 0, 0, 0)) {
            break;
        }
    }
    esp_nn_set_softmax_scratch_buf(NULL);
#endif
}
