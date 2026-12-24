/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/* The scratch buffer pointers that esp_nn_set_<op>_scratch_buf() sets.
 *
 * By default (CONFIG_NN_PER_TASK_SCRATCH off) each is one pointer shared by
 * all tasks, as it always was: these macros expand to the plain static.
 *
 * With CONFIG_NN_PER_TASK_SCRATCH, each task also keeps the pointer it set
 * itself (thread-local). A kernel uses the calling task's own pointer once
 * that task has set one, and otherwise the shared pointer, which still holds
 * the last one set by any task. So a buffer set once and used from other
 * tasks still works, and tasks that each set their own buffer can run kernels
 * at the same time.
 *
 * ESP_NN_SCRATCH_BORROW and ESP_NN_SCRATCH_RESTORE are for a call that lends
 * a kernel another buffer for its own duration and then puts the old one back
 * (the batched fully connected 1x1 path). With CONFIG_NN_PER_TASK_SCRATCH they
 * change only the calling task's own pointer, and restore puts back whether
 * that task had set one, so the shared pointer and other tasks are left
 * alone. One level deep: a pointer used with them is declared with
 * ESP_NN_SCRATCH_BORROW_DECL. */

#include <stdbool.h>

#if defined(__has_include)
#if __has_include("sdkconfig.h")
#include "sdkconfig.h"
#endif
#endif

#if defined(CONFIG_NN_PER_TASK_SCRATCH)

#define ESP_NN_SCRATCH_PTR(type, name)          \
    static type name##_shared;                  \
    static __thread type name##_task;           \
    static __thread bool name##_task_set

#define ESP_NN_SCRATCH_GET(name) \
    (name##_task_set ? name##_task : name##_shared)

#define ESP_NN_SCRATCH_SET(name, value) do {    \
        name##_shared = (value);                \
        name##_task = name##_shared;            \
        name##_task_set = true;                 \
    } while (0)

#define ESP_NN_SCRATCH_BORROW_DECL(name) \
    static __thread bool name##_saved_set

#define ESP_NN_SCRATCH_BORROW(name, value, saved) do {  \
        *(saved) = name##_task;                         \
        name##_saved_set = name##_task_set;             \
        name##_task = (value);                          \
        name##_task_set = true;                         \
    } while (0)

#define ESP_NN_SCRATCH_RESTORE(name, saved) do {        \
        name##_task = (saved);                          \
        name##_task_set = name##_saved_set;             \
    } while (0)

#else

#define ESP_NN_SCRATCH_PTR(type, name) static type name
#define ESP_NN_SCRATCH_GET(name) (name)
#define ESP_NN_SCRATCH_SET(name, value) ((name) = (value))
#define ESP_NN_SCRATCH_BORROW_DECL(name) typedef int esp_nn_scratch_borrow_unused_##name
#define ESP_NN_SCRATCH_BORROW(name, value, saved) do { \
        *(saved) = (name);                             \
        (name) = (value);                              \
    } while (0)
#define ESP_NN_SCRATCH_RESTORE(name, saved) ((name) = (saved))

#endif
