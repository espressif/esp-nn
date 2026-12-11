/*
 * SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @brief   Prints the message of an error path, such as a scratch buffer that was not set
 *
 * @note    Defaults to `printf`. To build without the C library's `printf`, define it before
 *          the esp-nn sources are compiled, for example as an empty macro:
 *          `-D'ESP_NN_LOG_ERROR(...)='`.
 */
#ifndef ESP_NN_LOG_ERROR
#include <stdio.h>
#define ESP_NN_LOG_ERROR(...)   printf(__VA_ARGS__)
#endif
