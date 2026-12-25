# ESP-NN Kernel Performance

CPU cycles for one call of each s8 kernel, measured with the benchmark app in `bench_app/`.

- **ANSI C** is the portable reference kernel.
- **Optimized** is the target kernel.
- **Ratio** is ANSI C cycles over optimized cycles.

Setup per chip:

- **ESP32-S3:** 240 MHz, QPI PSRAM at 80 MHz, 64 KB data cache.
- **ESP32-P4:** 360 MHz, HEX PSRAM at 200 MHz, 128 KB L2 cache.
- **ESP32-S31:** 320 MHz, data in internal memory. PIE runs on core 1 only, and ESP-IDF moves
  tasks that use the optimized kernels to core 1.
- **ESP32:** 240 MHz, data in internal memory. Conv and depthwise run on the MAC16 unit.
- **ESP32-C3:** 160 MHz, data in internal memory. No SIMD: the optimized kernels are plain C.

The "Memory" column says where the tensors were.

## Convolution

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | input(10,10), filter(64x1x1x64), pad(0,0), stride(1,1) | 4727761 | 123356 | 38.33 | External |
| ESP32-S3 | input(8,8), filter(16x1x1x16), pad(0,0), stride(1,1) | 316375 | 17714 | 17.86 | External |
| ESP32-S3 | input(8,8), filter(64x3x3x3), pad(0,0), stride(1,1) | 1349661 | 71027 | 19.00 | External |
| ESP32-S3 | input(8,8), filter(16x3x3x16), pad(0,0), stride(2,2), SAME | 359827 | 18659 | 19.28 | Internal |
| ESP32-P4 | input(10,10), filter(64x1x1x64), pad(0,0), stride(1,1) | 4041323 | 135391 | 29.85 | External |
| ESP32-P4 | input(8,8), filter(16x1x1x16), pad(0,0), stride(1,1) | 258382 | 13313 | 19.41 | External |
| ESP32-P4 | input(10,10), filter(64x3x3x3), pad(0,0), stride(1,1) | 1803610 | 64460 | 27.98 | External |
| ESP32-S31 | input(10,10), filter(64x1x1x64), pad(0,0), stride(1,1) | 4112714 | 134972 | 30.47 | Internal |
| ESP32-S31 | input(8,8), filter(16x1x1x16), pad(0,0), stride(1,1) | 269713 | 13278 | 20.31 | Internal |
| ESP32-S31 | input(10,10), filter(64x3x3x3), pad(0,0), stride(1,1) | 1799955 | 64103 | 28.08 | Internal |
| ESP32 | input(10,10), filter(64x1x1x64), pad(0,0), stride(1,1) | 5319365 | 557370 | 9.54 | Internal |
| ESP32 | input(8,8), filter(16x1x1x16), pad(0,0), stride(1,1) | 362155 | 41125 | 8.81 | Internal |
| ESP32 | input(8,8), filter(64x3x3x3), pad(0,0), stride(1,1) | 1555669 | 146380 | 10.63 | Internal |
| ESP32 | input(10,10), filter(64x3x3x3), pad(0,0), stride(1,1) | 2766529 | 248834 | 11.12 | Internal |
| ESP32 | input(8,8), filter(16x3x3x16), pad(0,0), stride(2,2), SAME | 405397 | 57879 | 7.00 | Internal |
| ESP32-C3 | input(10,10), filter(64x1x1x64), pad(0,0), stride(1,1) | 5075293 | 2494522 | 2.03 | Internal |
| ESP32-C3 | input(8,8), filter(16x1x1x16), pad(0,0), stride(1,1) | 325216 | 169087 | 1.92 | Internal |
| ESP32-C3 | input(8,8), filter(64x3x3x3), pad(0,0), stride(1,1) | 1237914 | 531205 | 2.33 | Internal |
| ESP32-C3 | input(10,10), filter(64x3x3x3), pad(0,0), stride(1,1) | 2202089 | 945690 | 2.33 | Internal |
| ESP32-C3 | input(8,8), filter(16x3x3x16), pad(0,0), stride(2,2), SAME | 374592 | 169142 | 2.21 | Internal |

The rows above come from bench_app runs:

- ESP32-S3 at 240 MHz, ESP-IDF v6.1. Two runs gave the same cycles.
- ESP32-P4 revision v3.2, ESP-IDF v6.1, median of 9 runs. bench_app asks for 360 MHz, which this revision runs at 400 MHz.
- ESP32-S31 revision v0.0 at 320 MHz, ESP-IDF master (v6.2-dev), median of 9 runs.

The ESP32 rows come from ESP32-D0WD-V3 revision v3.0 at 240 MHz, ESP-IDF v6.0, with no PSRAM.
Each value is the median of 9 bench_app runs.

The ESP32-C3 rows come from an ESP32-C3 at 160 MHz, ESP-IDF v5.5.1, median of 9 runs.
They were measured with an earlier loop order of this kernel and were not repeated.

The next table compares the generic RISC-V kernel before and after it computed four output
channels at a time, on an ESP32-C3 at 160 MHz with ESP-IDF v6.0.3. It gives cycles, with the
same filters in internal RAM and in flash. It comes from a standalone benchmark, not from
bench_app.

| Input | Filter | Filter bytes | RAM: before | RAM: after | Speedup | Flash: before | Flash: after | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10x10x64 | 64x1x1x64 | 4096 | 3354874 | 2557165 | 1.31x | 3457272 | 2711702 | 1.27x |
| 6x6x128 | 128x1x1x128 | 16384 | 4413404 | 3249272 | 1.36x | 5387584 | 3580774 | 1.50x |
| 4x4x256 | 256x1x1x256 | 65536 | 7484965 | 5398056 | 1.39x | 12424889 | 6391054 | 1.94x |
| 8x8x16 | 16x3x3x16 | 2304 | 719765 | 446678 | 1.61x | 741441 | 487720 | 1.52x |
| 8x8x3 | 64x3x3x3 | 1728 | 1318727 | 556449 | 2.37x | 1318728 | 587868 | 2.24x |
| 5x5x64 | 64x3x3x64 | 36864 | 2407598 | 1574133 | 1.53x | 4012438 | 2087580 | 1.92x |
| 4x4x64 | 112x3x3x64 | 64512 | 1872447 | 1225919 | 1.53x | 3121828 | 1946382 | 1.60x |
| 3x3x64 | 64x3x3x64, one output pixel | 36864 | 267016 | 267030 | 1.00x | 452820 | 453732 | 1.00x |
| 1x1x256 | 256x1x1x256, one output pixel | 65536 | 467970 | 467998 | 1.00x | 784746 | 785072 | 1.00x |
| 3x3x16 | 16x3x3x16, one output pixel | 2304 | 20021 | 12875 | 1.56x | 20597 | 14015 | 1.47x |

## Depthwise Convolution

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | input(18,18), pad(0,0), stride(1,1), filter: 1x3x3x16 | 1138116 | 86358 | 13.18 | External |
| ESP32-S3 | input(12,12), pad(1,1), stride(1,1), filter: 8x5x5x4 | 1280646 | 260656 | 4.91 | External |
| ESP32-S3 | input (1, 384), pad(0,1), stride(1,1), filter: 1x3x1x128 | 10740507 | 2135842 | 5.03 | Internal |
| ESP32-S3 | input (1, 192), pad(0,1), stride(1,2), filter: 1x3x1x256 | 5359220 | 1071014 | 5.00 | Internal |
| ESP32-P4 | input(18,18), pad(0,0), stride(1,1), filter: 1x3x3x16 | 812483 | 27485 | 29.56 | External |
| ESP32-P4 | input(10,10), pad(1,1), stride(1,1), filter: 1x3x3x16 | 299164 | 12141 | 24.64 | Internal |
| ESP32-P4 | input(12,12), pad(1,1), stride(1,1), filter: 8x5x5x4 | 1028039 | 566793 | 1.81 | External |
| ESP32-P4 | input (1, 384), pad(0,1), stride(1,1), filter: 1x3x1x128 | 6989766 | 467029 | 14.97 | Internal |
| ESP32-P4 | input (1, 192), pad(0,1), stride(1,2), filter: 1x3x1x256 | 3487858 | 242700 | 14.37 | Internal |
| ESP32-S31 | input(18,18), pad(0,0), stride(1,1), filter: 1x3x3x16 | 812032 | 27626 | 29.39 | Internal |
| ESP32-S31 | input(10,10), pad(1,1), stride(1,1), filter: 1x3x3x16 | 298699 | 12260 | 24.36 | Internal |
| ESP32-S31 | input(12,12), pad(1,1), stride(1,1), filter: 8x5x5x4 | 1032306 | 575970 | 1.79 | Internal |
| ESP32-S31 | input (1, 384), pad(0,1), stride(1,1), filter: 1x3x1x128 | 6951956 | 459558 | 15.13 | Internal |
| ESP32-S31 | input (1, 192), pad(0,1), stride(1,2), filter: 1x3x1x256 | 3464350 | 237854 | 14.57 | Internal |
| ESP32 | input(18,18), pad(0,0), stride(1,1), filter: 1x3x3x16 | 1305418 | 141854 | 9.20 | Internal |
| ESP32 | input (16, 16), pad(0,0), stride(1,1) filter: 1x3x3x16 | 998830 | 106683 | 9.36 | Internal |
| ESP32 | out(10,10), pad(1,1), stride(1,1), filter: 1x3x3x16 | 485210 | 57930 | 8.38 | Internal |
| ESP32 | input(12,12), pad(1,1), stride(1,1), filter: 8x5x5x4 | 1459094 | 894820 | 1.63 | Internal |
| ESP32 | input (1, 384), pad(0,1), stride(1,1), filter: 1x3x1x128 | 12439754 | 6680341 | 1.86 | Internal |
| ESP32 | input (1, 192), pad(0,1), stride(1,2), filter: 1x3x1x256 | 6206598 | 3323718 | 1.87 | Internal |

The ESP32-P4 depthwise rows were measured with the ESP32-P4 at 400 MHz.

On ESP32 only 3x3 depthwise runs on MAC16. The other filters run the generic kernel.

## Fully Connected

| Chip | Data info | ANSI C | Optimized | Ratio | Cores | Memory |
| ---- | --------- | -----: | --------: | ----: | ----: | ------ |
| ESP32-S3 | len: 271, ch = 3, non-zero input offset | 8447 | 770 | 10.97 | 1 | Internal |
| ESP32-S3 | len: 384, ch = 512, non-zero input offset | 2007117 | 47332 | 42.41 | 1 | Internal |
| ESP32-S3 | len: 384, ch = 512, non-zero input offset | 2007117 | 34818 | 57.65 | 2 | Internal |
| ESP32-P4 | len: 271, ch = 3, non-zero input offset | 7572 | 1510 | 5.01 | 1 | Internal |
| ESP32-P4 | len: 384, ch = 512, non-zero input offset | 1823280 | 128593 | 14.18 | 1 | Internal |
| ESP32-P4 | len: 384, ch = 512, non-zero input offset | 1823374 | 71370 | 25.55 | 2 | Internal |
| ESP32-S31 | len: 271, ch = 3, non-zero input offset | 7547 | 1475 | 5.11 | 1 | Internal |

### Batched Fully Connected (Weight Zero-Point 0)

Optimized is the 1×1 scratch path, and Cores is how many cores that path uses after `esp_nn_dual_core_enable()`.

| Chip | Data info | ANSI C | Optimized | Ratio | Cores | Memory |
| ---- | --------- | -----: | --------: | ----: | ----: | ------ |
| ESP32-S3 | batch: 16, len: 64, ch: 64 | 753650 | 47009 | 16.03 | 1 | Internal |
| ESP32-S3 | batch: 32, len: 64, ch: 128 | 3014051 | 185091 | 16.28 | 1 | Internal |
| ESP32-S3 | batch: 4, len: 128, ch: 192 | 1056319 | 92467 | 11.42 | 1 | Internal |
| ESP32-S3 | batch: 4, len: 128, ch: 200 | 1100290 | 63290 | 17.38 | 2 | Internal |
| ESP32-S3 | batch: 48, len: 160, ch: 32 | 2607913 | 105845 | 24.64 | 1 | Internal |
| ESP32-S3 | batch: 64, len: 128, ch: 256 | 22544884 | 718330 | 31.39 | 2 | Internal |
| ESP32-P4 | batch: 16, len: 64, ch: 64 | 657470 | 62621 | 10.50 | 2 | Internal |
| ESP32-P4 | batch: 32, len: 64, ch: 128 | 2632680 | 131883 | 19.96 | 2 | Internal |
| ESP32-P4 | batch: 4, len: 128, ch: 192 | 936243 | 61539 | 15.21 | 2 | Internal |
| ESP32-P4 | batch: 4, len: 128, ch: 200 | 975182 | 63822 | 15.28 | 2 | Internal |
| ESP32-P4 | batch: 48, len: 160, ch: 32 | 2318600 | 91881 | 25.23 | 2 | Internal |
| ESP32-P4 | batch: 64, len: 128, ch: 256 | 19977571 | 516458 | 38.68 | 2 | Internal |
| ESP32-P4 | batch: 15, len: 64, ch: 64 | 617231 | 68243 | 9.04 | 1 | Internal |
| ESP32-S31 | batch: 15, len: 64, ch: 64 | 617265 | 68323 | 9.03 | 1 | Internal |

## Elementwise Add

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | size = 1615 | 271410 | 60397 | 4.49 | External |
| ESP32-P4 | size = 1615 | 185008 | 80108 | 2.31 | External |
| ESP32-S31 | size = 1615 | 184064 | 80108 | 2.30 | Internal |

These rows use parameters outside the ESP32-P4/S31 vector path, so they run the scalar code there.

## Elementwise Add, TFLite Parameters

Left shift 20 and the multiplier and shift ranges of a MobileNetV2 residual add.

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | size = 1615 | 271412 | 58562 | 4.63 | External |
| ESP32-P4 | size = 1615 | 188249 | 25024 | 7.52 | External |
| ESP32-S31 | size = 1615 | 187025 | 24734 | 7.56 | Internal |

The add rows were measured with the ESP32-P4 at 400 MHz.

## Elementwise Multiply

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | size = 1615 | 117961 | 6783 | 17.39 | External |
| ESP32-P4 | size = 1615 | 72756 | 9413 | 7.73 | External |
| ESP32-S31 | size = 1615 | 72748 | 9260 | 7.86 | Internal |

## Channel Broadcast Multiply

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | 49 positions x 576 channels | 2097974 | 148998 | 14.08 | External |
| ESP32-P4 | 49 positions x 576 channels | 1245229 | 160931 | 7.74 | External |
| ESP32-S31 | 49 positions x 576 channels | 1242538 | 155958 | 7.97 | Internal |

The multiply rows were measured with the ESP32-P4 at 400 MHz.

## Max Pooling

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | input(16,16), filter(1x3x3x16) | 489650 | 11955 | 40.96 | Internal |
| ESP32-P4 | input(16,16), filter (1x3x3x16) | 319944 | 10020 | 31.93 | Internal |
| ESP32-S31 | input(16,16), filter(1x3x3x16) | 322799 | 9978 | 32.35 | Internal |

The max pooling rows were measured with the ESP32-P4 at 400 MHz.

## Average Pooling

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | input(16,16), filter(1x3x3x16) | 427293 | 118052 | 3.62 | Internal |
| ESP32-P4 | input(16,16), filter (1x3x3x16) | 303210 | 84401 | 3.59 | Internal |
| ESP32-S31 | input(16,16), filter(1x3x3x16) | 297200 | 75257 | 3.95 | Internal |

## ReLU6

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | size: 1615 | 1125 | 98 | 11.48 | Internal |
| ESP32-P4 | size, 1615 | 1195 | 154 | 7.76 | Internal |
| ESP32-S31 | size: 1615 | 625 | 123 | 5.08 | Internal |

## Hard Swish

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-P4 | size: 12544 | 703970 | 516582 | 1.36 | External |
| ESP32-S31 | size: 12544 | 620950 | 421618 | 1.47 | Internal |

## Softmax

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-S3 | h: 8, w: 32 | 15209 | 11107 | 1.37 | Internal |
| ESP32-P4 | width: 256 | 14260 | 8587 | 1.66 | Internal |
| ESP32-S31 | h: 8, w: 32 | 12090 | 8225 | 1.47 | Internal |

## Mean

| Chip | Data info | ANSI C | Optimized | Ratio | Memory |
| ---- | --------- | -----: | --------: | ----: | ------ |
| ESP32-P4 | 7x7x16 | 10113 | 4686 | 2.16 | Internal |
| ESP32-S31 | 7x7x16 | 10447 | 4399 | 2.37 | Internal |
