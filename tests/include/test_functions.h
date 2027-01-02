/*
 * SPDX-FileCopyrightText: 2020-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */


#include <stdint.h>

/* pass/fail tallies for the whole run, printed as the machine-readable verdict */
extern uint32_t esp_nn_test_passed;
extern uint32_t esp_nn_test_failed;
extern uint32_t esp_nn_test_skipped;

/* Set while another task runs esp-nn kernels next to the suite (the
 * dual-core contention test). Suites must not restart the dual-core
 * worker then: esp_nn_dual_core_disable() needs no other task in esp-nn. */
extern volatile int esp_nn_test_worker_shared;

/* The dual-core worker's lowest free stack in bytes over the suites so
 * far (UINT32_MAX before the first reading). Suites call
 * esp_nn_test_note_worker_stack() before esp_nn_dual_core_disable(),
 * which deletes the worker and its high-water mark. */
extern uint32_t esp_nn_test_worker_stack_min;
void esp_nn_test_note_worker_stack(void);

/* Jobs the dual-core worker has finished (esp-nn built with
 * ESP_NN_TEST_HOOKS, as in test_app). */
extern volatile uint32_t esp_nn_test_worker_jobs;

void esp_nn_test_pass(void);
void esp_nn_test_fail(void);
void esp_nn_test_skip(void);

/* int8_t ops tests */
void esp_nn_add_elementwise_s8_test();
void esp_nn_mul_elementwise_s8_test();
void esp_nn_mul_broadcast_channel_s8_test();
void esp_nn_mul_s8_sweep_test();
void esp_nn_add_s8_sweep_test();

void esp_nn_depthwise_conv_s8_test();
void esp_nn_conv_s8_test();

void esp_nn_avg_pool_s8_test();
void esp_nn_max_pool_s8_test();

void esp_nn_fully_connected_s8_test();
void esp_nn_fully_connected_per_ch_s8_test();
void esp_nn_fully_connected_per_ch_s8_batch_test();
void esp_nn_fully_connected_per_ch_s8_batch_1x1_test();
void esp_nn_fully_connected_align_s8_test();
void esp_nn_alignment_s8_test();
void esp_nn_fully_connected_large_s8_test();
void esp_nn_fully_connected_dual_core_s8_test();
void esp_nn_fully_connected_per_ch_s8_batch_dual_core_test();

void esp_nn_relu6_s8_test();

void esp_nn_softmax_s8_test();
void esp_nn_softmax_dual_core_s8_test(void);

void esp_nn_hard_swish_s8_test();
void esp_nn_mean_nhwc_s8_test();
void esp_nn_dual_core_test(void);
void esp_nn_per_task_scratch_test(void);

/* uint8_t ops tests */
void esp_nn_add_elementwise_u8_test();

void esp_nn_depthwise_conv_u8_test();
void esp_nn_conv_u8_test();

void esp_nn_avg_pool_u8_test();
void esp_nn_max_pool_u8_test();

void esp_nn_fully_connected_u8_test();

/* instructions test functions */
void compare_instructions_test();
void arith_instructions_test();
void min_max_instructions_test();
void bitwise_instructions_test();
void load_store_instructions_test();
