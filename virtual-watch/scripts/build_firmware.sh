#!/usr/bin/env bash
set -euo pipefail

cd /opt/zephyr-workspace
export ZEPHYR_SDK_INSTALL_DIR=/opt/toolchains/zephyr-sdk-1.0.1
export PATH="${ZEPHYR_SDK_INSTALL_DIR}/gnu/arm-zephyr-eabi/bin:${PATH}"
BUILD_LOG=/tmp/virtual-watch-zephyr-build.log
west build -p always -b nrf52840dk/nrf52840 /workspace/virtual-watch/firmware \
  -d /workspace/virtual-watch/firmware/build 2>&1 | tee "$BUILD_LOG"
cp "$BUILD_LOG" /workspace/virtual-watch/firmware/build/zephyr-build.log
arm-zephyr-eabi-gcc --version | head -n 1 > /workspace/virtual-watch/firmware/build/toolchain.txt
python3 /workspace/virtual-watch/scripts/write_memory_report.py \
  /workspace/virtual-watch/firmware/build/zephyr/zephyr.elf \
  /workspace/virtual-watch/firmware/build/memory_report.json
test -s /workspace/virtual-watch/firmware/build/zephyr/zephyr.hex
printf 'BUILD_STATUS=OK\n'
