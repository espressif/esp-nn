/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* Scratch buffers and tasks.
 *
 * 0. A buffer one task sets is used by a task that has not set one, as it
 *    always was. This holds with or without CONFIG_NN_PER_TASK_SCRATCH.
 *
 * With CONFIG_NN_PER_TASK_SCRATCH, each task keeps the buffer it set:
 * 1. Another task unsets the conv and depthwise scratch buffers; this task's
 *    kernels still use the buffers it set and give the same results.
 * 2. Another task sets its own buffers; this task's kernels do not write to
 *    them.
 * 3. Two tasks, one on each core where there are two, run conv and depthwise
 *    in a loop, each with its own shapes, data and buffers, and give the same
 *    results as each task alone.
 * 4. On the chips where the batched fully connected call runs as a 1x1
 *    convolution, a task that has not set a conv buffer still uses the one
 *    another task sets after that call. */

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sdkconfig.h"
#include <esp_nn.h>
#include <esp_nn_multicore.h>
#include "esp_nn_fc_internal.h"
#include "test_functions.h"
#include "test_utils.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"

/* Kernels store 128-bit vectors to the stack: keep task stacks out of the
 * ESP32-P4's LP RAM. MALLOC_CAP_SIMD is missing before IDF v5.3.3 and
 * v5.4.1; MALLOC_CAP_DMA also excludes LP RAM there. Chips without a SIMD
 * region take plain internal RAM. */
#ifndef MALLOC_CAP_SIMD
#define MALLOC_CAP_SIMD MALLOC_CAP_DMA
#endif

#define PTS_ITERATIONS  200
#define PTS_STACK       6144

#if defined(CONFIG_NN_OPTIMIZED) && (defined(CONFIG_IDF_TARGET_ESP32S3) || \
        defined(CONFIG_IDF_TARGET_ESP32P4) || defined(CONFIG_IDF_TARGET_ESP32S31))
#define PTS_FC_VIA_CONV 1
#endif

/* A batched fully connected shape that runs as a 1x1 convolution on S3, P4
 * and S31. */
#define PTS_FC_BATCHES  16
#define PTS_FC_ROW      32
#define PTS_FC_OUT      16

/* 3x3 conv and depthwise conv, SAME padding. */
static const conv_params_t conv_prm = {.in_offset = 7, .out_offset = -3, .stride = {1, 1},
                                       .padding = {1, 1}, .dilation = {0, 0},
                                       .activation = {-128, 127}};
/* 1x1 conv: on the chips with the generic RISC-V kernels, the only one that
 * takes a scratch buffer. */
static const conv_params_t conv_1x1_prm = {.in_offset = 7, .out_offset = -3, .stride = {1, 1},
                                           .padding = {0, 0}, .dilation = {1, 1},
                                           .activation = {-128, 127}};
static const dw_conv_params_t dw_prm = {.in_offset = 7, .out_offset = -3, .ch_mult = 1,
                                        .stride = {1, 1}, .padding = {1, 1}, .dilation = {0, 0},
                                        .activation = {-128, 127}};

/* One shape with its data and its results with no other task running kernels. */
typedef struct {
    data_dims_t in_dims;
    data_dims_t conv_out_dims;
    data_dims_t dw_out_dims;
    data_dims_t conv_filter_dims;
    data_dims_t dw_filter_dims;
    int in_size;
    int conv_out_size;
    int dw_out_size;
    int8_t *input;
    int8_t *conv_filter;
    int8_t *dw_filter;
    int32_t *bias;
    int32_t *shift;
    int32_t *mult;
    int8_t *conv_ref;
    int8_t *conv_1x1_ref;
    int8_t *dw_ref;
    int conv_scratch_size;
    int dw_scratch_size;
} pts_data_t;

typedef struct {
    const pts_data_t *d;
    void *conv_scratch;
    void *dw_scratch;
    int8_t *out;
    SemaphoreHandle_t done;
    SemaphoreHandle_t go;
    volatile uint32_t mismatches;
    volatile int fc_took_conv;
} pts_task_t;

static void *pts_alloc(int size)
{
    return size > 0 ? heap_caps_aligned_alloc(16, size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : NULL;
}

static bool pts_data_init(pts_data_t *d, int wd, int ht, int ch, int out_ch, unsigned seed)
{
    memset(d, 0, sizeof(*d));
    d->in_dims = (data_dims_t) {.width = wd, .height = ht, .channels = ch, .extra = 1};
    d->conv_out_dims = (data_dims_t) {.width = wd, .height = ht, .channels = out_ch, .extra = 1};
    d->dw_out_dims = (data_dims_t) {.width = wd, .height = ht, .channels = ch, .extra = 1};
    d->conv_filter_dims = (data_dims_t) {.width = 3, .height = 3, .channels = ch, .extra = 1};
    d->dw_filter_dims = (data_dims_t) {.width = 3, .height = 3, .channels = 0, .extra = 0};
    d->in_size = wd * ht * ch;
    d->conv_out_size = wd * ht * out_ch;
    d->dw_out_size = wd * ht * ch;
    const int quant_ch = out_ch > ch ? out_ch : ch;

    d->input = pts_alloc(d->in_size);
    d->conv_filter = pts_alloc(9 * ch * out_ch);
    d->dw_filter = pts_alloc(9 * ch);
    d->bias = pts_alloc(quant_ch * sizeof(int32_t));
    d->shift = pts_alloc(quant_ch * sizeof(int32_t));
    d->mult = pts_alloc(quant_ch * sizeof(int32_t));
    d->conv_ref = pts_alloc(d->conv_out_size);
    d->conv_1x1_ref = pts_alloc(d->conv_out_size);
    d->dw_ref = pts_alloc(d->dw_out_size);
    d->conv_scratch_size = esp_nn_get_conv_scratch_size(&d->in_dims, &d->conv_filter_dims,
                                                        &d->conv_out_dims, &conv_prm);
    /* The 3x3 and the 1x1 conv run with the same buffer. */
    const data_dims_t filter_1x1_dims = {.width = 1, .height = 1, .channels = ch, .extra = 1};
    const int size_1x1 = esp_nn_get_conv_scratch_size(&d->in_dims, &filter_1x1_dims,
                                                      &d->conv_out_dims, &conv_1x1_prm);
    if (size_1x1 > d->conv_scratch_size) {
        d->conv_scratch_size = size_1x1;
    }
    d->dw_scratch_size = esp_nn_get_depthwise_conv_scratch_size(&d->in_dims, &d->dw_filter_dims,
                                                                &d->dw_out_dims, &dw_prm);
    if (!(d->input && d->conv_filter && d->dw_filter && d->bias && d->shift && d->mult &&
            d->conv_ref && d->conv_1x1_ref && d->dw_ref)) {
        return false;
    }

    srand(seed);
    for (int i = 0; i < d->in_size; i++) {
        d->input[i] = rand() % 256 - 128;
    }
    for (int i = 0; i < 9 * ch * out_ch; i++) {
        d->conv_filter[i] = rand() % 256 - 128;
    }
    for (int i = 0; i < 9 * ch; i++) {
        d->dw_filter[i] = rand() % 256 - 128;
    }
    for (int i = 0; i < quant_ch; i++) {
        d->bias[i] = rand() % 2001 - 1000;
        d->shift[i] = -8 - rand() % 3;
        d->mult[i] = 0x50000000 + rand() % 0x10000000;
    }
    return true;
}

static void pts_data_free(pts_data_t *d)
{
    heap_caps_free(d->input);
    heap_caps_free(d->conv_filter);
    heap_caps_free(d->dw_filter);
    heap_caps_free(d->bias);
    heap_caps_free(d->shift);
    heap_caps_free(d->mult);
    heap_caps_free(d->conv_ref);
    heap_caps_free(d->conv_1x1_ref);
    heap_caps_free(d->dw_ref);
}

static int pts_out_size(const pts_data_t *d)
{
    return d->conv_out_size > d->dw_out_size ? d->conv_out_size : d->dw_out_size;
}

static void pts_conv(const pts_data_t *d, int8_t *out)
{
    const quant_data_t q = {.shift = d->shift, .mult = d->mult};
    esp_nn_conv_s8(&d->in_dims, d->input, &d->conv_filter_dims, d->conv_filter, d->bias,
                   &d->conv_out_dims, out, &conv_prm, &q);
}

/* 1x1 with the first weights of the 3x3 filter. */
static void pts_conv_1x1(const pts_data_t *d, int8_t *out)
{
    const quant_data_t q = {.shift = d->shift, .mult = d->mult};
    const data_dims_t filter_dims = {.width = 1, .height = 1,
                                     .channels = d->in_dims.channels, .extra = 1};
    esp_nn_conv_s8(&d->in_dims, d->input, &filter_dims, d->conv_filter, d->bias,
                   &d->conv_out_dims, out, &conv_1x1_prm, &q);
}

static void pts_dw(const pts_data_t *d, int8_t *out)
{
    const quant_data_t q = {.shift = d->shift, .mult = d->mult};
    esp_nn_depthwise_conv_s8(&d->in_dims, d->input, &d->dw_filter_dims, d->dw_filter, d->bias,
                             &d->dw_out_dims, out, &dw_prm, &q);
}

/* The reference is the result in this task with no other task running
 * kernels: bit-exactness against the ANSI kernels is checked elsewhere. */
static void pts_data_ref(pts_data_t *d, void *conv_scratch, void *dw_scratch)
{
    esp_nn_set_conv_scratch_buf(conv_scratch);
    esp_nn_set_depthwise_conv_scratch_buf(dw_scratch);
    pts_conv(d, d->conv_ref);
    pts_conv_1x1(d, d->conv_1x1_ref);
    pts_dw(d, d->dw_ref);
}

/* Runs conv with the buffer set before; returns 1 if the result differs from
 * the reference. */
static uint32_t pts_run_conv(const pts_data_t *d, int8_t *out)
{
    memset(out, 0x55, d->conv_out_size);
    pts_conv(d, out);
    return memcmp(out, d->conv_ref, d->conv_out_size) != 0;
}

/* Runs conv, 1x1 conv and depthwise once with the scratch buffers set before; returns
 * the number of results that differ from the reference. */
static uint32_t pts_run(const pts_data_t *d, int8_t *out)
{
    uint32_t bad = pts_run_conv(d, out);
    memset(out, 0x55, d->conv_out_size);
    pts_conv_1x1(d, out);
    bad += memcmp(out, d->conv_1x1_ref, d->conv_out_size) != 0;
    memset(out, 0x55, d->dw_out_size);
    pts_dw(d, out);
    bad += memcmp(out, d->dw_ref, d->dw_out_size) != 0;
    return bad;
}

static void pts_shared_task(void *arg)
{
    pts_task_t *t = (pts_task_t *) arg;
    t->mismatches = pts_run(t->d, t->out);
    xSemaphoreGive(t->done);
    vTaskSuspend(NULL);
}

static void pts_unset_task(void *arg)
{
    pts_task_t *t = (pts_task_t *) arg;
    esp_nn_set_conv_scratch_buf(NULL);
    esp_nn_set_depthwise_conv_scratch_buf(NULL);
    xSemaphoreGive(t->done);
    vTaskSuspend(NULL);
}

static void pts_set_task(void *arg)
{
    pts_task_t *t = (pts_task_t *) arg;
    esp_nn_set_conv_scratch_buf(t->conv_scratch);
    esp_nn_set_depthwise_conv_scratch_buf(t->dw_scratch);
    xSemaphoreGive(t->done);
    vTaskSuspend(NULL);
}

static bool pts_all_bytes(const void *buf, int size, uint8_t value)
{
    for (int i = 0; i < size; i++) {
        if (((const uint8_t *) buf)[i] != value) {
            return false;
        }
    }
    return true;
}

static void pts_loop_task(void *arg)
{
    pts_task_t *t = (pts_task_t *) arg;
    for (int i = 0; i < PTS_ITERATIONS; i++) {
        esp_nn_set_conv_scratch_buf(t->conv_scratch);
        esp_nn_set_depthwise_conv_scratch_buf(t->dw_scratch);
        t->mismatches += pts_run(t->d, t->out);
    }
    xSemaphoreGive(t->done);
    vTaskSuspend(NULL);
}

#if defined(PTS_FC_VIA_CONV)
/* Runs one batched fully connected call through the 1x1 convolution with its
 * own buffer, then, once the other task has set a conv buffer, a conv that
 * relies on that buffer. This task sets no conv buffer itself. */
static void pts_fc_task(void *arg)
{
    pts_task_t *t = (pts_task_t *) arg;
    int8_t *in = t->out;
    int8_t *filter = in + PTS_FC_BATCHES * PTS_FC_ROW;
    int8_t *fc_out = filter + PTS_FC_ROW * PTS_FC_OUT;
    for (int i = 0; i < PTS_FC_BATCHES * PTS_FC_ROW + PTS_FC_ROW * PTS_FC_OUT; i++) {
        in[i] = (int8_t) (i * 37);
    }
    t->fc_took_conv = esp_nn_fc_per_ch_s8_batch_via_conv(
            in, 3, PTS_FC_ROW, filter, 0, t->d->bias, fc_out, PTS_FC_OUT, -3,
            t->d->shift, t->d->mult, -128, 127, PTS_FC_BATCHES, t->conv_scratch,
            esp_nn_get_fc_batch_scratch_size(PTS_FC_BATCHES, PTS_FC_ROW, PTS_FC_OUT));
    xSemaphoreGive(t->done);
    xSemaphoreTake(t->go, portMAX_DELAY);
    t->mismatches = pts_run_conv(t->d, t->out);
    xSemaphoreGive(t->done);
    vTaskSuspend(NULL);
}
#endif

static TaskHandle_t pts_start(TaskFunction_t fn, const char *name, pts_task_t *t,
                              StackType_t *stack, StaticTask_t *tcb, BaseType_t core)
{
    return xTaskCreateStaticPinnedToCore(fn, name, PTS_STACK, t, uxTaskPriorityGet(NULL),
                                         stack, tcb, core);
}

/* A helper gives done and then suspends itself, so it may still be running
 * on the other core when this task wakes. Deleting a task that runs on the
 * other core only queues it for the idle task, while its stack and TCB are
 * reused or freed next: wait until it has suspended. */
static void pts_stop(TaskHandle_t h)
{
    if (h == NULL) {
        return;
    }
    for (int i = 0; i < 1000 && eTaskGetState(h) != eSuspended; i++) {
        vTaskDelay(1);
    }
    vTaskDelete(h);
}

void esp_nn_per_task_scratch_test(void)
{
    printf("\n######## Running %s ##########\n", __FUNCTION__);

    /* Two shapes and data sets, so a task that used the other task's buffer
     * would find different contents there. */
    pts_data_t da, db;
    bool ok = pts_data_init(&da, 12, 12, 16, 16, 1234);
    ok = pts_data_init(&db, 10, 10, 32, 24, 5678) && ok;

    pts_task_t self = {.d = &da}, a = {.d = &da}, b = {.d = &db};
    self.conv_scratch = pts_alloc(da.conv_scratch_size);
    self.dw_scratch = pts_alloc(da.dw_scratch_size);
    a.conv_scratch = pts_alloc(da.conv_scratch_size);
    a.dw_scratch = pts_alloc(da.dw_scratch_size);
    b.conv_scratch = pts_alloc(db.conv_scratch_size);
    b.dw_scratch = pts_alloc(db.dw_scratch_size);
    self.out = pts_alloc(pts_out_size(&da));
    a.out = pts_alloc(pts_out_size(&da));
    b.out = pts_alloc(pts_out_size(&db));
    self.done = xSemaphoreCreateCounting(2, 0);
    a.done = self.done;
    b.done = self.done;
    const uint32_t stack_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_SIMD | MALLOC_CAP_8BIT;
    const uint32_t stack_caps_plain = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    StackType_t *stack_a = heap_caps_malloc_prefer(PTS_STACK, 2, stack_caps, stack_caps_plain);
    StackType_t *stack_b = heap_caps_malloc_prefer(PTS_STACK, 2, stack_caps, stack_caps_plain);
    StaticTask_t *tcb_a = heap_caps_malloc(sizeof(StaticTask_t), stack_caps_plain);
    StaticTask_t *tcb_b = heap_caps_malloc(sizeof(StaticTask_t), stack_caps_plain);

    ok = ok && self.out && a.out && b.out && self.done &&
         stack_a && stack_b && tcb_a && tcb_b &&
         (da.conv_scratch_size <= 0 || (self.conv_scratch && a.conv_scratch)) &&
         (da.dw_scratch_size <= 0 || (self.dw_scratch && a.dw_scratch)) &&
         (db.conv_scratch_size <= 0 || b.conv_scratch) &&
         (db.dw_scratch_size <= 0 || b.dw_scratch);
    if (!ok) {
        TEST_FAIL("per-task scratch: allocation failed\n");
        goto out;
    }

    pts_data_ref(&db, b.conv_scratch, b.dw_scratch);
    pts_data_ref(&da, self.conv_scratch, self.dw_scratch);

    const BaseType_t this_core = xPortGetCoreID();
    const BaseType_t other_core = portNUM_PROCESSORS > 1 ? !this_core : this_core;

    /* 0. A task that has not set a buffer uses the one this task set. */
    TaskHandle_t h_a = pts_start(pts_shared_task, "pts_shared", &a, stack_a, tcb_a, other_core);
    if (h_a == NULL || xSemaphoreTake(self.done, pdMS_TO_TICKS(10000)) != pdTRUE) {
        TEST_FAIL("per-task scratch: the other task did not run\n");
    } else if (a.mismatches != 0) {
        TEST_FAIL("per-task scratch: a task that set no buffer did not use the one set by another task\n");
    } else {
        TEST_PASS("per-task scratch: a task that set no buffer uses the one set by another task\n");
    }
    pts_stop(h_a);
    a.mismatches = 0;

#if !defined(CONFIG_NN_PER_TASK_SCRATCH)
    TEST_SKIP("per-task scratch: CONFIG_NN_PER_TASK_SCRATCH is off\n");
#else
    /* 1. Another task unsets the buffers after this task set its own. */
    h_a = pts_start(pts_unset_task, "pts_unset", &self, stack_a, tcb_a, other_core);
    if (h_a == NULL || xSemaphoreTake(self.done, pdMS_TO_TICKS(10000)) != pdTRUE) {
        TEST_FAIL("per-task scratch: the other task did not run\n");
    } else if (pts_run(&da, self.out) != 0) {
        TEST_FAIL("per-task scratch: another task's set call changed this task's buffers\n");
    } else {
        TEST_PASS("per-task scratch: another task's set call leaves this task's buffers\n");
    }
    pts_stop(h_a);

    /* 2. Another task sets its own buffers after this task set its own: this
     * task's kernels must not write to them. */
    if (db.conv_scratch_size > 0) {
        memset(b.conv_scratch, 0x5a, db.conv_scratch_size);
    }
    if (db.dw_scratch_size > 0) {
        memset(b.dw_scratch, 0x5a, db.dw_scratch_size);
    }
    h_a = pts_start(pts_set_task, "pts_set", &b, stack_a, tcb_a, other_core);
    if (h_a == NULL || xSemaphoreTake(self.done, pdMS_TO_TICKS(10000)) != pdTRUE) {
        TEST_FAIL("per-task scratch: the other task did not run\n");
    } else if (pts_run(&da, self.out) != 0) {
        TEST_FAIL("per-task scratch: wrong results after another task set its buffers\n");
    } else if (!pts_all_bytes(b.conv_scratch, db.conv_scratch_size, 0x5a) ||
               !pts_all_bytes(b.dw_scratch, db.dw_scratch_size, 0x5a)) {
        TEST_FAIL("per-task scratch: this task's kernels wrote to another task's buffers\n");
    } else {
        TEST_PASS("per-task scratch: this task's kernels leave another task's buffers alone\n");
    }
    pts_stop(h_a);

    /* 3. A task on each core runs kernels at the same time with its own
     * shape, data and buffers. The dual-core worker is off for this part, so
     * it checks only the scratch buffers: contention with the worker is the
     * dual_core suite's job. */
    const bool worker_was_active = esp_nn_dual_core_active();
    esp_nn_dual_core_disable();
    h_a = pts_start(pts_loop_task, "pts_a", &a, stack_a, tcb_a, this_core);
    TaskHandle_t h_b = pts_start(pts_loop_task, "pts_b", &b, stack_b, tcb_b, other_core);
    bool finished = h_a != NULL && h_b != NULL &&
                    xSemaphoreTake(self.done, pdMS_TO_TICKS(120000)) == pdTRUE &&
                    xSemaphoreTake(self.done, pdMS_TO_TICKS(120000)) == pdTRUE;
    if (!finished) {
        TEST_FAIL("per-task scratch: the kernel tasks did not finish\n");
    } else if (a.mismatches != 0 || b.mismatches != 0) {
        TEST_FAIL("per-task scratch: %" PRIu32 " and %" PRIu32 " of %d results differ with two tasks running kernels\n",
                  a.mismatches, b.mismatches, 3 * PTS_ITERATIONS);
    } else {
        TEST_PASS("per-task scratch: %d conv, 1x1 conv and depthwise runs in each of two tasks match the reference\n",
                  PTS_ITERATIONS);
    }
    pts_stop(h_a);
    pts_stop(h_b);
    if (worker_was_active) {
        esp_nn_dual_core_enable();
    }

#if defined(PTS_FC_VIA_CONV)
    /* 4. The batched fully connected call lends its buffer to the conv and
     * then puts back what the calling task had: here no buffer of its own,
     * so the task still follows the one this task sets afterwards. */
    {
        const int fc_scratch_size = esp_nn_get_fc_batch_scratch_size(PTS_FC_BATCHES, PTS_FC_ROW,
                                                                     PTS_FC_OUT);
        const int fc_bytes = PTS_FC_BATCHES * PTS_FC_ROW + PTS_FC_ROW * PTS_FC_OUT +
                             PTS_FC_BATCHES * PTS_FC_OUT;
        const int out_bytes = fc_bytes > pts_out_size(&da) ? fc_bytes : pts_out_size(&da);
        pts_task_t f = {.d = &da, .done = self.done};
        f.conv_scratch = pts_alloc(fc_scratch_size);
        f.out = pts_alloc(out_bytes);
        f.go = xSemaphoreCreateBinary();
        esp_nn_set_conv_scratch_buf(NULL);
        TaskHandle_t h_f = NULL;
        if (f.conv_scratch == NULL || f.out == NULL || f.go == NULL) {
            TEST_FAIL("per-task scratch: allocation failed\n");
        } else if ((h_f = pts_start(pts_fc_task, "pts_fc", &f, stack_a, tcb_a, other_core)) == NULL ||
                   xSemaphoreTake(self.done, pdMS_TO_TICKS(10000)) != pdTRUE) {
            TEST_FAIL("per-task scratch: the other task did not run\n");
        } else if (!f.fc_took_conv) {
            TEST_FAIL("per-task scratch: the batched fully connected call did not run as a 1x1 conv\n");
        } else {
            esp_nn_set_conv_scratch_buf(self.conv_scratch);
            xSemaphoreGive(f.go);
            if (xSemaphoreTake(self.done, pdMS_TO_TICKS(10000)) != pdTRUE) {
                TEST_FAIL("per-task scratch: the other task did not finish\n");
            } else if (f.mismatches != 0) {
                TEST_FAIL("per-task scratch: after a batched fully connected call, a task that set no conv buffer did not use the one set by another task\n");
            } else {
                TEST_PASS("per-task scratch: after a batched fully connected call, a task that set no conv buffer uses the one set by another task\n");
            }
        }
        pts_stop(h_f);
        heap_caps_free(f.conv_scratch);
        heap_caps_free(f.out);
        if (f.go != NULL) {
            vSemaphoreDelete(f.go);
        }
    }
#endif /* PTS_FC_VIA_CONV */
#endif /* CONFIG_NN_PER_TASK_SCRATCH */

out:
    esp_nn_set_conv_scratch_buf(NULL);
    esp_nn_set_depthwise_conv_scratch_buf(NULL);
    pts_data_free(&da);
    pts_data_free(&db);
    heap_caps_free(self.conv_scratch);
    heap_caps_free(self.dw_scratch);
    heap_caps_free(a.conv_scratch);
    heap_caps_free(a.dw_scratch);
    heap_caps_free(b.conv_scratch);
    heap_caps_free(b.dw_scratch);
    heap_caps_free(self.out);
    heap_caps_free(a.out);
    heap_caps_free(b.out);
    heap_caps_free(stack_a);
    heap_caps_free(stack_b);
    heap_caps_free(tcb_a);
    heap_caps_free(tcb_b);
    if (self.done != NULL) {
        vSemaphoreDelete(self.done);
    }
}
