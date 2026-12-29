/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @brief   Prints the message of an error path, such as a scratch buffer that was not set
 *
 * @note    Defaults to `printf`. To build without the C library's `printf`, define it on the
 *          compiler command line as an empty macro: `-D'ESP_NN_LOG_ERROR(...)='`. To call
 *          another function, set `ESP_NN_LOG_HEADER` to a header that declares the function
 *          and defines the macro: `-D'ESP_NN_LOG_HEADER="my_esp_nn_log.h"'`. Give the full
 *          path, or add its directory to the include path.
 */
#ifdef ESP_NN_LOG_HEADER
#include ESP_NN_LOG_HEADER
#endif

#ifndef ESP_NN_LOG_ERROR
#include <stdio.h>
#define ESP_NN_LOG_ERROR(...)   printf(__VA_ARGS__)
#endif
