# Research Project Master Context
## Energy-Efficient Event-Driven Wearable Sensing Using TinyML, Edge and Cloud Computing

### 1. Research Objective

Develop and evaluate an energy-efficient wearable sensing architecture that reduces unnecessary wireless transmission through local sensor processing, event detection, intelligent buffering and hierarchical computation.

The central research question:

**Can intelligent local processing and selective data transmission reduce wearable energy consumption while maintaining acceptable event-detection accuracy, communication reliability and latency?**

The target is a virtual wearable inspired by premium commercial fitness trackers, using the Nordic nRF52840 as its representative MCU.

This is an experimental reference platform, not an exact reproduction of WHOOP or Fitbit hardware.

---

### 2. Overall Architecture

Three computational layers:

**Layer 1 — Wearable MCU (nRF52840)**
- Multimodal sensor acquisition.
- Circular buffering.
- DSP-based event detection.
- TinyML inference.
- Event retention and selective BLE transmission.

**Layer 2 — Smartphone Edge**
- Receives wearable data.
- Performs more complex inference.
- Provides contextual analysis.
- Decides whether cloud escalation is necessary.

**Layer 3 — Cloud**
- Advanced inference.
- Computationally expensive analysis.
- Historical and contextual processing.
- Potential model improvement.

The intended hierarchy is:

Sensors → Wearable DSP/TinyML → Selective BLE transmission → Smartphone inference → Optional cloud escalation.

---

### 3. Target Hardware

Nordic nRF52840:

- ARM Cortex-M4F.
- 64 MHz.
- 256 KB RAM.
- 1 MB Flash.
- BLE-capable MCU.

Simulation environment:
- Renode.
- Docker-based development environment.
- Zephyr RTOS.
- TensorFlow Lite Micro.
- CMSIS-NN where compatible.

Existing repository: `virtual-watch/`

Its Dockerfile, Compose configuration and Renode machine configuration are already prepared according to the current project status. Actual firmware integration and execution remain pending.

---

### 4. Sensor Schema

Nine planned modalities:

1. Accelerometer.
2. Gyroscope.
3. PPG.
4. ECG.
5. EDA.
6. Skin temperature.
7. Barometer.
8. Ambient light.
9. GPS.

The schema supports:
- Different sampling rates.
- Monotonic timestamps.
- Multi-rate sensor windows.
- Parallel quality masks.
- Missing, dropped, degraded and clipped data states.

Quality codes:

VALID=0, CLIPPED=1, DEGRADED=2, DROPPED=3, SENSOR_OFF=4, UNAVAILABLE=5.

The schema and validation engine have been implemented and tested.

Important design rule: missing sensor measurements must never be silently represented as genuine zero-valued measurements.

---

### 5. Completed Work

#### Step 1 — Sensor Schema
Completed.

Files include:
- `phase-a/config/sensor_schema.yaml`
- `phase-a/src/sensor_schema.py`
- `phase-a/src/sensor_record.py`

Validation includes timestamp monotonicity, sampling jitter and signal-range checks.

#### Step 2 — Dataset Adapters
Implemented.

Datasets:
- UCI HAR.
- PAMAP2.
- WESAD.

Adapters preserve dataset-specific labels and sensor characteristics.

WESAD archive was CRC-validated and all 15 available subject pickle files were restored and verified.

UCI HAR is the initial activity-recognition benchmark. Its signals are already preprocessed and segmented, so it is not treated as raw wearable acquisition data.

#### Step 3 — Circular Buffer + DSP Event Engine
Implemented.

Initial experimental configuration:
- 20-second rolling buffer.
- 2-second windows.
- 1-second overlap.
- 5-second pre-event retention.
- 2-second post-event capture.

DSP methods include lightweight signal-processing triggers such as thresholds, variance, RMS and signal-quality checks.

Transmission policies include:
- Continuous transmission.
- Periodic batching.
- Threshold-triggered transmission.
- DSP-triggered transmission.

#### Step 4 — Tiny 1D CNN Student
Completed initial implementation.

Purpose: UCI HAR activity classification, not general health-event detection.

Architecture:
- Conv1D: 16 filters, kernel 5.
- Conv1D: 32 filters, kernel 5.
- MaxPooling1D: pool size 2.
- Conv1D: 32 filters, kernel 3.
- Global Average Pooling.
- Dense: 16.
- Output: 6 activity classes.

Missing-data validity masks are included in model preprocessing.

Training:
- 19 training participants.
- 5 validation participants.
- 6 test participants.
- 6,513 training windows.
- 1,711 validation windows.
- 2,075 test windows.
- 50 epochs.

FP32 results:
- Accuracy: 79.52%.
- Macro F1: 0.7957.
- Parameters: 7,302.
- MACs per window: 506,208.
- FP32 weight storage: 29,208 bytes.
- Static activation estimate: 37,016 bytes.
- Saved Keras file: 131,352 bytes.

All 22 tests passed at the end of Step 4.

#### Step 5 — INT8 Quantization
Completed.

The FP32 model was converted using full integer quantization.

Calibration:
- 256 windows.
- All 19 training participants.
- No validation or test subjects used.

Quantized model:
- `phase-a/student/model_int8.tflite`
- `phase-a/student/model_int8.h`

Results:

| Metric | FP32 | INT8 |
|---|---:|---:|
| Accuracy | 79.52% | 79.33% |
| Macro F1 | 0.7957 | 0.7940 |
| Prediction agreement | — | 98.99% |

Additional:
- Accuracy reduction: 0.19 percentage points.
- Probability MAE: 0.00267.
- Probability RMSE: 0.01202.
- TFLite file size: 18,568 bytes.
- Parameters: 7,302.
- MACs/window: 506,208.
- Weights and activations: INT8.
- Biases: INT32.

All 28 tests passed.

Operator-level TFLite Micro compatibility was checked. Firmware compilation and actual MCU execution have not yet occurred.

---

### 6. Current Project Status

Phase A: Model Development — completed through Step 5.

Phase B: Virtual Wearable — next.

Current next task:

**Step 6 — Zephyr + TensorFlow Lite Micro Integration.**

The existing INT8 model must be integrated into embedded firmware without retraining or requantization.

---

### 7. Remaining Roadmap

#### Phase B — Embedded Wearable Deployment

Step 6: Zephyr + TFLite Micro integration.
- Pin compatible dependencies.
- Configure nRF52840 target.
- Integrate TFLM.
- Use CMSIS-NN where supported.
- Register model operators.
- Configure tensor arena.
- Load the INT8 model.

Step 7: Firmware compilation.
- Compile firmware.
- Resolve linker and memory issues.
- Generate ELF and HEX artifacts.

Step 8: Renode execution.
- Boot firmware.
- Run actual model inference on emulated Cortex-M4F.
- Verify UART output and predicted activity.

Step 9: Resource profiling.
- Measure Flash.
- Measure RAM and tensor arena.
- Measure inference cycles and latency.
- Estimate or measure energy using a separate power model.

Step 10: Full wearable pipeline.
- Integrate sensor inputs.
- Circular buffer.
- DSP triggers.
- CNN inference.
- Event manager.
- Transmission queue.

#### Phase C — Edge and Cloud

Step 11: BLE communication simulation.
Step 12: Smartphone edge inference.
Step 13: Cloud inference.
Step 14: Hierarchical wearable-edge-cloud routing.

The routing system should decide which computation belongs on the wearable, smartphone or cloud.

#### Phase D — Research Experiments

Compare:

1. Continuous transmission.
2. Periodic batching.
3. Threshold-triggered transmission.
4. DSP-triggered transmission.
5. TinyML-triggered transmission.
6. Hierarchical edge-cloud transmission.

Evaluate:
- Bytes transmitted.
- BLE connection and packet overhead.
- Energy consumption.
- Detection accuracy.
- False triggers.
- Missed events.
- End-to-end latency.
- MCU memory and computation.
- Packet error rate and communication reliability.

Distinguish batching savings from event suppression savings. Batching reduces fixed radio-event overhead only when it actually reduces transmission or connection events. Selective transmission reduces the amount of data sent.

#### Phase E — Research Evaluation and Publication

- Subject-independent evaluation.
- Cross-dataset experiments.
- Ablation studies.
- Buffer-size and batch-size optimization.
- DSP versus TinyML comparisons.
- Energy-versus-accuracy analysis.
- Statistical significance.
- Limitations and reproducibility.
- Final research paper and architecture diagrams.

---

### 8. Current Shortcomings and Research Risks

1. UCI HAR classification is not equivalent to health-event detection.
2. The CNN has only been evaluated on UCI HAR so far.
3. Stress, fall and cardiovascular-event models are not implemented.
4. DSP and CNN event detection have not yet been compared using a common event definition.
5. MCU inference latency and actual RAM usage are not measured.
6. Energy results are not yet available.
7. Renode does not provide a complete realistic BLE radio energy model by default.
8. Commercial wearable hardware specifications are reference inspiration, not verified replicas.
9. Dataset sampling rates, preprocessing and sensor placements differ; cross-dataset comparisons need careful harmonization.
10. The current 20-second multimodal buffer must be checked against actual memory constraints before being placed on the MCU.
11. SensorLM is not deployed on the nRF52840. It may be explored later as a cloud-side teacher or distillation source, but is not a current dependency.

---

### 9. Research Methodology

Use a staged experimental methodology:

1. Establish a reproducible sensor and dataset representation.
2. Implement local buffering and DSP baselines.
3. Train a compact activity-recognition model.
4. Quantize and export the model.
5. Deploy the model into embedded firmware.
6. Execute it on the emulated MCU.
7. Profile computational and memory requirements.
8. Build edge and cloud processing layers.
9. Compare transmission and computation policies.
10. Quantify energy, accuracy, reliability and latency trade-offs.

All comparisons must use identical workloads, clearly defined labels and subject-independent evaluation where applicable.

Separate measured results from simulation estimates.

---

### 10. Important Working Rules

- Inspect the existing repository before modifying it.
- Reuse existing schema, adapters and interfaces.
- Do not silently replace working components.
- Preserve the FP32 checkpoint as a reference.
- Do not retrain or requantize during firmware integration.
- Do not invent hardware performance measurements.
- Keep dataset label spaces separate.
- Never call activity recognition general anomaly detection.
- Document every experiment and update STATUS.md.
- Run tests after every significant implementation.
- Prioritize implementation and reproducible results over unnecessary architecture expansion.

---

### 11. Immediate Next Action

Start Step 6:

Inspect `virtual-watch/` and produce a compatibility report for Zephyr, TensorFlow Lite Micro, CMSIS-NN and nRF52840.

Then implement the minimal embedded inference application using the existing `model_int8.h`.

The first successful milestone is:

**Boot the Zephyr firmware in Renode, execute one INT8 inference on the emulated Cortex-M4F, and print the predicted activity over UART.**