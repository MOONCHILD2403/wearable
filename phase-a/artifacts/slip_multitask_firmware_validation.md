# Multitask TFLM Firmware Validation

An isolated Zephyr application imported the generated Phase 3 INT8 model and ran it on Renode's nRF52840 machine. Existing Phase A firmware, DSP logic and model artifacts were not changed. The target is Zephyr 4.5.0 with the repository's pinned TFLM/CMSIS-NN and SDK versions. The firmware compiled for `nrf52840dk/nrf52840`; the Renode test booted, allocated tensors and invoked inference on held-out participant vectors.

## Build and memory

- ELF and HEX were generated. Linked footprint: **391,008 B Flash (37.29% of 1 MiB)** and **145,152 B RAM (55.37% of 256 KiB)**, including the embedded test vectors and reserved tensor arena.
- TFLM arena used **35,840 B** out of the **131,072 B** reserved.
- Main stack was configured at 8,192 B; Renode reported a peak use of **2,824 B**, with 5,368 B minimum unused.
- Model: 90,584 B; 57,214 deployed parameters; 2,449,152 MACs/window. The model has 19 TFLM builtin operator types and no float operators.

## Held-out Python/Renode comparison

The exporter used only test-participant windows and preserved INT8 input quantization. Firmware validates both input and all four output scales/zero points before invoking inference. The 26-vector smoke set covered all six UCI HAR classes, 12 PAMAP2 classes present in the locked test split, all five sleep stages and three held-out PPG-DaLiA HR participants. Six PAMAP2 labels have no test participant support in the locked split and therefore are absent from this small vector set; the full Python test-set evaluation remains the complete metric source.

- Task-specific class/HR-tolerance agreement: **25/26 (96.15%)**.
- One UCI HAR class-ID mismatch: vector 3, `WALKING_UPSTAIRS`. Python's quantized logits tie for classes 0 and 2 at 7, so `argmax` chooses class 0. Embedded TFLM gives class 0 a 6 and class 2 a 7, a one-LSB difference, so it chooses class 2. This remains a real prediction disagreement, despite the near-tie.
- All-head output tensors were byte-identical on **1/26** vectors; the relevant task output was byte-identical on **7/26**. Other output tensors differ numerically even where the relevant prediction agrees.
- HR output differed by at most **1 INT8 LSB** across the three HR vectors.

This is partial prediction parity, not full parity. The mismatch is explicitly asserted in the integration regression test so later changes cannot silently erase or widen it.

## Timing scope

`k_cycle_get_32()` is configured at 32,768 Hz in this Zephyr build. Renode reported 10,994–11,059 ticks per invocation, mean 11,044 ticks (337.04 ms at that configured rate). This is **Renode simulated timing only** and is not a measured nRF52840 board latency. No physical latency, RAM, stack or energy claim is made.

Machine-readable details: [`slip_multitask_firmware_validation.json`](slip_multitask_firmware_validation.json). Raw UART capture: `virtual-watch/firmware_multitask/build/uart_output.txt`.
