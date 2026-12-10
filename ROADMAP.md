# Wearable Research Roadmap

- [x] Phase A: UCI HAR Tiny CNN, full integer TFLite export, Zephyr/TFLM integration, Renode parity, and multimodal pipeline.
- [x] Phase 2: Five-dataset SLIP teacher cache and matched supervised/distilled multitask students.
- [x] Phase 2.1: One-pass label, split, preprocessing, and metric comparability audit; no confirmed defect.
- [x] Phase 3: Full integer quantization of the selected SLIP-distilled student; same-window held-out evaluation and operator/memory report. One Renode UCI HAR tie-case prediction mismatch is recorded.
- [x] Phase 4: Separate experimental Zephyr/TFLM/Renode target; build, held-out inference, partial prediction parity, and resource report completed. Physical measurements remain unclaimed.

- [x] BIDSleep storage audit, exact-duplicate scan, same-volume 10-participant hard-link subset, adapter validation and deletion plan.
- [x] Native Windows CUDA PyTorch environment installed in an isolated D: venv; GTX 1650 CUDA training-step verification passed.
- [x] Freeze the two deployed student roles: multimodal semantic encoder and event trigger. Bounded NormWear v1.0.0 vs SLIP probes completed on valid three-axis accelerometer windows with exact held-out sample IDs; see the overnight sprint report.
- [x] Execute the approved exact BIDSleep deletion manifest; verify retained subset hashes, adapter, stage coverage, tests, and actual disk recovery.
- [x] Run validation-first Student 1 A/B/C training on the five existing caches with BIDSleep restricted to the approved 6/2/2 subset; select using validation only and evaluate held-out test once.
- [x] Export selected Student 1 as full-int8 TFLite using participant-balanced training-only calibration; measure same-window INT8 regression and preserve both conversion attempts.
- [x] Implement and unit-test a bounded DSP-candidate routing policy for Student 2; keep DSP as the trigger baseline because no event labels support learned policy training.
- [ ] Fine-tune with QAT after significant PTQ regression; finish only after a validated quantized evaluation.
- [ ] Build isolated `firmware_final` and run the ten-vector Renode parity/resource test after the Docker engine is available.

BLE, smartphone integration, cloud inference, large-scale experiments and physical energy measurement remain out of scope.

- [x] Bounded NormWear source/checkpoint audit and frozen WESAD/PAMAP2 probes; no NormWear2 or full student training.
- [x] Final Student 1 A/B/C training, validation selection and held-out evaluation are complete; Student 2 remains DSP-first because no event labels exist for policy learning.
- [x] Custom random-init specialist teachers and matched FP32 shared Student 1 A/B distillation completed; validation selected the supervised control. See `phase-a/artifacts/custom_teachers_student1_fp32_report.md`.

## Final Student 1 A/B/C and two-component validation

- Student 1 selected B_SLIP on validation; held-out FP32 test and participant-balanced full-int8 calibration/evaluation are documented in `phase-a/artifacts/final_execution_report.md`.
- PTQ INT8 materially regresses UCI HAR, PAMAP2, and HR. Do not deploy it as performance-equivalent; QAT remains open.
- Student 2 stays DSP-first. The isolated Zephyr source and vectors are prepared, but Docker-engine unavailability prevented firmware build and Renode execution.
