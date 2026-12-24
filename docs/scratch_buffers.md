# Scratch Buffers

Some kernels need a scratch buffer. The caller owns it, and each kernel has a pair of functions:

* `esp_nn_get_<op>_scratch_size(...)` returns the bytes one call needs for the given shapes and parameters.
* `esp_nn_set_<op>_scratch_buf(buf)` hands the buffer to the kernel. Call it before the kernel runs.

The pairs are `conv`, `depthwise_conv`, `softmax`, `mean` and `hard_swish`. The batched fully connected call takes its buffer as an argument instead, sized by `esp_nn_get_fc_batch_scratch_size()`.

A typical flow, as in esp-tflite-micro's kernels:

```c
/* At setup: size and allocate. */
int size = esp_nn_get_conv_scratch_size(&input_dims, &filter_dims, &output_dims, &conv_params);
void *scratch = size > 0 ? heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT) : NULL;

/* Per call. */
esp_nn_set_conv_scratch_buf(scratch);
esp_nn_conv_s8(&input_dims, input, &filter_dims, filter, bias, &output_dims, output,
               &conv_params, &quant_data);
```

* The size depends on the target and on the ESP-NN version, as well as on the shapes. A size computed with one version is only valid for that version.
* The set call stores a pointer that the kernels share, so two tasks must not run kernels that use the same buffer at the same time.

## Several Tasks

By default the scratch pointer is shared by all tasks, so two tasks that run kernels at the same time, for example a TensorFlow Lite Micro interpreter on each core, overwrite each other's pointer.

With `CONFIG_NN_PER_TASK_SCRATCH` (ESP-NN > Scratch buffers per task), each task also keeps the pointer it sets (thread-local):

* A task that has set a buffer uses its own. Tasks that each set their own buffer before their calls, as esp-tflite-micro's kernels do, can run kernels at the same time, on one core or both.
* A task that has not set one uses the last buffer set by any task, as without the option. So a buffer set once and used from other tasks still works, but then those tasks must not run kernels at the same time.
* A task that has set its own buffer keeps using it until it sets another one itself. Another task's set call no longer reaches it, so a buffer must not be changed or freed by a different task while the task that set it may still run kernels. For example, a task that reloads a model and replaces the buffer of an interpreter running in another task must have that task set the new buffer before freeing the old one.
* Setting NULL leaves the calling task with no buffer, as without the option. It does not go back to the shared buffer.
* On the ESP32-S3, the preferred buffers set with `esp_nn_set_conv_preferred_scratch_buf()` and `esp_nn_set_depthwise_conv_preferred_scratch_buf()` are kept per task in the same way. Each task that runs kernels at the same time as another must set its own preferred buffer, or NULL, or it uses the last one set by any task.
* The batched fully connected call with a scratch buffer lends that buffer to the convolution for the call and then puts back the calling task's own pointer, or its use of the shared one. Other tasks are not affected.
* A caller that relies on this can check `CONFIG_NN_PER_TASK_SCRATCH` at build time.
* The thread-local pointers take a few dozen bytes in every task's stack.

## Scratch Sizes on Linux

Tools that compute scratch sizes ahead of time, such as code generators, can build the real getters on Linux instead of copying their arithmetic. The getters for each target are in plain C files with no target code:

| Target | Getter sources |
| --- | --- |
| ESP32-S3 | `src/convolution/esp_nn_scratch_sizes_esp32s3.c` |
| ESP32-P4, ESP32-S31 | `src/convolution/esp_nn_scratch_sizes_riscv_pie.c` |
| ESP32 | `src/convolution/esp_nn_scratch_sizes_esp32.c`, or `src/*/*_opt.c` with `CONFIG_NN_ESP32_MAC16` off |
| Other chips | `src/*/*_opt.c` |

Build them with the macros that `sdkconfig.h` sets on the device, `CONFIG_IDF_TARGET_<TARGET>=1` and `CONFIG_NN_OPTIMIZED=1`, plus the `src/*/*_ansi.c` files. `esp_nn.h` then maps `esp_nn_get_conv_scratch_size()` and the other getters to the target's functions, as on the device.

For example, `sizes.c`:

```c
#include <stdio.h>
#include <esp_nn.h>

int main(void)
{
    data_dims_t input = {.width = 56, .height = 56, .channels = 16};
    data_dims_t filter = {.width = 3, .height = 3, .channels = 16};
    data_dims_t output = {.width = 56, .height = 56, .channels = 72};
    conv_params_t params = {.stride = {1, 1}, .padding = {1, 1}, .dilation = {1, 1}};
    printf("conv scratch: %d bytes\n",
           esp_nn_get_conv_scratch_size(&input, &filter, &output, &params));
    return 0;
}
```

Built for ESP32-P4 from the root of the ESP-NN repository:

```sh
gcc -std=c11 -DCONFIG_IDF_TARGET_ESP32P4=1 -DCONFIG_NN_OPTIMIZED=1 \
    -Iinclude -Isrc/common -Isrc/convolution \
    sizes.c src/convolution/esp_nn_scratch_sizes_riscv_pie.c src/*/*_ansi.c -lm -o sizes
./sizes
```

For ESP32-S3, use `CONFIG_IDF_TARGET_ESP32S3=1` and `esp_nn_scratch_sizes_esp32s3.c`. For ESP32, use `CONFIG_IDF_TARGET_ESP32=1`, `CONFIG_NN_ESP32_MAC16=1` and `esp_nn_scratch_sizes_esp32.c`. Without `CONFIG_NN_ESP32_MAC16`, as when it is off in `sdkconfig`, ESP32 builds the generic getters from `src/*/*_opt.c`. For other chips, use their `CONFIG_IDF_TARGET_*` macro and `src/*/*_opt.c`.
