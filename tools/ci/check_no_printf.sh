#!/bin/bash
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: Apache-2.0
#
# Fail if the esp-nn library refers to printf.
#
# Kernels print through ESP_NN_LOG_ERROR. A build that defines it as an empty
# macro must not pull in printf. GCC turns some printf calls into puts or
# putchar, so those count too.
#
# Run after a build with an empty macro (default build dir: test_app/build):
#   tools/ci/check_no_printf.sh [build-dir]
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
build=${1:-$root/test_app/build}
# The nm of the toolchain that built the target.
nm=${NM:-$(sed -n 's/^CMAKE_NM:FILEPATH=//p' "$build/CMakeCache.txt")}

if ! command -v "$nm" >/dev/null 2>&1; then
    echo "check_no_printf: nm not found: '$nm'" >&2
    exit 2
fi

lib=$build/esp-idf/esp-nn/libesp-nn.a
if [ ! -f "$lib" ]; then
    echo "check_no_printf: $lib not found" >&2
    exit 2
fi

symbols=$("$nm" -A -u "$lib")
hits=$(grep -E ' U (printf|puts|putchar)$' <<< "$symbols" || true)

if [ -n "$hits" ]; then
    echo "check_no_printf: $lib refers to printf:"
    echo "$hits"
    exit 1
fi

echo "check_no_printf: no reference to printf in esp-nn"
