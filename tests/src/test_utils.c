/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "test_utils.h"
#include <esp_nn_multicore.h>
#if ESP_NN_DUAL_CORE_SUPPORTED
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

uint32_t esp_nn_test_passed;
uint32_t esp_nn_test_failed;
uint32_t esp_nn_test_skipped;
volatile int esp_nn_test_worker_shared;
uint32_t esp_nn_test_worker_stack_min = UINT32_MAX;

void esp_nn_test_note_worker_stack(void)
{
#if ESP_NN_DUAL_CORE_SUPPORTED
    TaskHandle_t worker = xTaskGetHandle("esp_nn_worker");
    if (worker != NULL) {
        const uint32_t free_bytes = uxTaskGetStackHighWaterMark(worker);
        if (free_bytes < esp_nn_test_worker_stack_min) {
            esp_nn_test_worker_stack_min = free_bytes;
        }
    }
#endif
}

void esp_nn_test_pass(void)
{
    esp_nn_test_passed++;
}

void esp_nn_test_fail(void)
{
    esp_nn_test_failed++;
}

void esp_nn_test_skip(void)
{
    esp_nn_test_skipped++;
}
