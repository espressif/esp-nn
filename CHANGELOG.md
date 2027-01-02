# Changelog

All notable changes to esp-nn are listed here.
Each merge request adds its line under `[Unreleased]`. The release merge request renames that section to the new version.

## [Unreleased]

### Added

- `CONFIG_NN_PER_TASK_SCRATCH` (default off): each task also keeps the scratch buffer it sets with `esp_nn_set_<op>_scratch_buf()` (thread-local). Tasks that each set their own buffer can run kernels at the same time, for example a TensorFlow Lite Micro interpreter on each core; a task that has not set one uses the last buffer set by any task, as before. It covers the scratch buffers of convolution, depthwise convolution, softmax and hard swish on the ESP32-S3, convolution and depthwise convolution on the ESP32, convolution, depthwise convolution and softmax on the ESP32-P4 and ESP32-S31, and the generic softmax. Off, nothing changes.
- Error messages: the kernels print them through the `ESP_NN_LOG_ERROR` macro, which defaults to `printf`. Define it as an empty macro to build without `printf`, or set `ESP_NN_LOG_HEADER` to a header that defines it to call another function (#77).

### Performance

- Convolution on RISC-V: the generic kernel computes four output channels at a time. ESP32-C2, C3, C5, C6 and H2 use it for every convolution. ESP32-P4 and ESP32-S31 use it for small filter windows and for the last output rows of some convolutions.
- 1x1 convolution on the RISC-V chips without PIE: four pixels by four output channels at a time, with a scratch buffer of 8 bytes per input channel, 2 KB at most. It covers 4 to 256 input channels and 8 or more output channels, both multiples of 4, without padding. `esp_nn_get_conv_scratch_size()` now returns that size where it returned 0. Without a buffer the kernel above runs, with the same output.
- ESP32-P4 and ESP32-S31: 1x1 and 3x3 im2col convolutions are faster on one core, by 5% to 26% on the ESP32-P4 `bench_app` shapes, and by up to 46% on larger MobileNetV2 and YOLO11n layer sizes. A filter larger than the L2 cache is read once per layer, and the requantization runs on PIE.
- ESP32-P4: after `esp_nn_dual_core_enable()`, more convolution layers split across both cores:
  - small 1x1 maps by output channels, so each core reads half of the filter;
  - the 3x3 im2col batch without padding, by rows;
  - the padded 3x3 tiled path, by rows.
- ESP32-P4: small 3x3 im2col maps and 16-pixel 1x1 maps with a small filter now stay on one core, where they are faster.

### Changed

- Scratch getters return what the kernels use, so TensorFlow Lite Micro arenas get smaller:
  - ESP32-P4 and ESP32-S31: 1x1 convolution, convolution without padding on the direct path, convolution without padding whose window is under 16 values, and grouped convolution that runs the reference loop. For example, MobileNetV3-small int8 under TensorFlow Lite Micro on ESP32-P4 uses 507,452 bytes of arena instead of 1,132,108.
  - ESP32-S3: 1x1 convolution whose input channels are not a multiple of 8, and grouped convolution that runs the reference loop.
  - `esp_nn_get_fc_batch_scratch_size` returns 0 for shapes below the chip's 1x1 floor. Those batches run the batched fully connected kernel, which uses no scratch.
- ESP32-P4: `CONFIG_NN_DUAL_CORE_WORKER_STACK_SIZE` is at least 3072, as the worker peaks at about 2.3 KB. Values of 2048 to 3071 in an `sdkconfig` no longer apply.
- ESP32-P4 and ESP32-S31: the task that calls `esp_nn_conv_s8` needs about 700 more bytes of stack for 1x1 and 3x3 im2col layers, for the requantization's accumulators.

### Fixed

- Build outside ESP-IDF: `esp_memory_utils.h` and `soc/soc.h` are included only when `ESP_PLATFORM` is defined (#78, #81).
- ESP32-S3 convolution: a 1x1 convolution with stride 1, no padding and no scratch buffer could crash. It now prints the error message and returns, unless the preferred scratch buffer covers the path. Some of these shapes ran without a scratch buffer before. They now need the buffer that `esp_nn_get_conv_scratch_size()` asks for (#77).
- ESP32-S3: depthwise convolution with a misaligned input wrote past the scratch size it reported when the filter is taller than the input, by up to about `2 * (filter_ht - input_ht) * input_wd * channels` bytes. This is in 1.5.0 and 1.6.0. These layers now ask for more scratch, also with an aligned input, so size the arena again after updating.
- Softmax: rows with 512 or more values at the row maximum gave 127 for every output. They now give -128, because every probability is below half an output step. This also holds from 4096 such values, where the sum of the row passed `INT32_MAX` (#57, #59).

## [1.6.0] - 2026-11-27

Faster kernels on every chip, and fixes for ESP32-P4 before rev v3.
Cycle counts per chip are in [docs/performance.md](docs/performance.md).

### Added

- ESP32: MAC16 kernels for convolution and depthwise convolution, selected by `CONFIG_NN_ESP32_MAC16` (default on).
- ESP32-S3 and ESP32-P4: opt-in dual-core execution for the plain fully connected APIs (#60).
- ESP32-P4 and ESP32-S31: weight-stationary batched fully connected kernel (#63).

### Performance

- ESP32-S3:
  - convolution: s8 MAC path, faster requant, im2col through the batched 1x1 kernel, and the remaining paths split across both cores;
  - depthwise convolution: int8 kernel for KxK filters with a channel multiplier of 1;
  - fully connected: one-pass s8 kernel with the input offset in the MAC;
  - max pooling: fast paths for 2x2 and 3x3 windows, and row bands.
- ESP32-P4 and ESP32-S31:
  - convolution and depthwise convolution: faster int8 kernels;
  - 1x1 convolution: the 16-pixel batch is transposed with PIE;
  - max pooling: fast paths for 2x2 and 3x3 windows, and row bands;
  - elementwise add and multiply: vector requant.

### Changed

- ESP32-S3: convolution and depthwise convolution ask for more scratch.
  - Convolution grows with the filter: a 3x3 convolution from 64 to 128 channels on 28x28 needs 57,616 B instead of 39,520 B, and a 1x1 from 960 to 1280 channels on 7x7 needs 55,872 B instead of 39,488 B. The largest scratch of MobileNet grows from 47 KB to 63 KB.
  - Depthwise convolution needs 24 B more per channel: 7x7x2048 3x3 needs 123,136 B instead of 73,760 B. Large maps with few channels need less.
  - Size the arena from the scratch getters again after updating.
- ESP32-P4 and ESP32-S31: convolution scratch on the im2col path grows by 12 B per output channel.
  - For example, a 3x3 convolution from 8 to 256 channels needs 5,368 B instead of 2,296 B.
  - Layers on the new lanes-as-channels kernel also hold a copy of the filter and about 2 KB more. These are layers with a window row of 2 to 31 bytes, 16 to 48 output channels and at least 256 output pixels, such as a first 3x3 layer on RGB input.
  - Size the arena from `esp_nn_get_conv_scratch_size()` again after updating.
- ESP32: convolution and depthwise convolution ask for up to about 16 KB of scratch per layer.
  - person_detection needs 98,780 B of arena instead of 82,308 B.
  - Turn off `CONFIG_NN_ESP32_MAC16` to keep the generic kernels and the scratch of 1.5.0.
- ESP32-P4 and ESP32-S31: depthwise convolution scratch grows by up to about 19 KB per layer, plus about 16 to 20 B per channel.
  - Layers of 8 to 15 channels, for example 48x48x8 with SAME padding: 32 B to 19,344 B.
  - Wide padded maps, for example 1920x1080x32: 128 B to 19,872 B.
  - Many channels, for example 7x7x2048 3x3 SAME: 8,192 B to 41,216 B, and 14x14x1152: 4,608 B to 27,888 B.
  - With the dual-core worker enabled, the worker allocates the same scratch again.
  - Size the arena from `esp_nn_get_depthwise_conv_scratch_size()` again after updating.
- The task that runs inference needs more stack: about 1 KB more on ESP32-S3 and 0.5 KB more on ESP32-P4.
- ESP32-S3: `CONFIG_NN_DUAL_CORE_WORKER_STACK_SIZE` is at least 3072, as the worker peaks at about 2.3 KB. Values of 2048 to 3071 in an `sdkconfig` no longer apply.
- ESP32-P4 and ESP32-S31: batched fully connected takes the 1x1 convolution path from a batch of 16. With the dual-core worker active, it takes it from a batch of 4 when there are at least 32 outputs.

### Fixed

- ESP32-P4 before rev v3 keeps only the low 12 bits of a hardware loop count. These ops returned wrong results since 1.3.0:
  - mean over 4096 or more positions;
  - softmax on rows of 65552 or more;
  - average pooling with a filter width of 4096 or more;
  - max pooling with a filter width of 4096 or more on 16 or more channels.

  This affects ESP32-P4 chips before rev v3: builds on ESP-IDF v5.3 and v5.4, and builds on v5.5 or later with `CONFIG_ESP32P4_SELECTS_REV_LESS_V3`.
- Activation limits outside int8 now give the reference results, for callers that pass them directly (TensorFlow Lite Micro never does):
  - ESP32-S3: elementwise multiply;
  - ESP32-P4 and ESP32-S31: max pooling.
- Softmax: no signed shifts into the sign bit (#55).
- ESP32-S3: elementwise add with aligned inputs and an output that is not 8-byte aligned wrote the output up to 7 bytes early, over the bytes before it (#73).

### CI

- The emulator tests run on the latest esp-emu, and cover ESP32-S3.

Thanks to James Lavrenz (@jameslavrenz), Alix Anneraud (@AlixANNERAUD), and Léa Guechoum (@Learistocats), whose multiply sweep test is from #64 and who fixed the ESP32-S3 add in #73.

## [1.5.0] - 2026-11-11

New API, fixes on ESP32-S3 and ESP32-P4, faster ESP32-S3 MUL.

- Dual-core claim: `esp_nn_dual_core_begin()` and `esp_nn_dual_core_end()`.
- `esp_nn_fully_connected_per_ch_s8_batch_scratch()` (#46).
- S3 and P4 scratch getters build on Linux.
- ESP32-P4: hardware loops follow the placement rules (#52, #53).
- Dual-core worker fixes.
- ESP32-S3: alignment gates for the vector paths (#43, #44).
- Convolution parity with the reference, S3 mean, pooling empty windows.
- ESP32-S3: MUL requantizes on QACC.

Thanks to James Lavrenz (@jameslavrenz) and Nicolas Liaudat (@nliaudat).

Earlier releases are listed on the [GitHub releases page](https://github.com/espressif/esp-nn/releases).

[Unreleased]: https://github.com/espressif/esp-nn/compare/v1.6.0...HEAD
[1.6.0]: https://github.com/espressif/esp-nn/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/espressif/esp-nn/compare/v1.4.2...v1.5.0
