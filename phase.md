Yes. That's exactly the direction I'd take, with one important distinction: **batching and event-triggered transmission are two different optimizations, and you can combine them.**

Your watch doesn't need to transmit every sensor window immediately. It can collect windows in a local buffer, decide which ones matter, and transmit selected windows together.

This can reduce BLE connection activity, packet overhead and radio wakeups.

# **1. How batching would work**

Consider a watch sampling six sensor channels at 50 Hz.

Each two-second window contains:

\\[ 100 \times 6 \times 2 = 1200 \text{ bytes} \\]

Instead of transmitting every two seconds:

**Continuous transmission**

**W1**

**W2**

**W3**

**W4**

**W5**

**W6**

Six windows, six transmission opportunities.

**Buffered transmission**

**Local buffer**

6 windows

**W1**

**W2**

**W3**

**W4**

**W5**

**W6**

Transmit selected windows together when a trigger or batch threshold is reached.

The watch can also discard routine windows, retain a rolling history, and preserve unusual windows for later transmission.

## **2. Does the nRF52840 have enough memory?**

Yes, for reasonable batches.

Your baseline nRF52840 has 256 KB RAM and 1 MB flash.

At 1,200 bytes per window:

| Buffered windows | RAM required |
| ---------------- | ------------ |
| 1                | 1.2 KB       |
| 5                | 6 KB         |
| 10               | 12 KB        |
| 20               | 24 KB        |
| 50               | 60 KB        |
| 100              | 120 KB       |

These are raw buffer sizes, excluding metadata and other firmware allocations.

I would initially allocate 16–32 KB for sensor buffering, subject to the model's tensor arena and firmware memory requirements.

You can also use external flash or internal flash for longer-term storage, but flash has write-endurance and energy considerations. It is not a replacement for RAM in a high-frequency circular buffer.

**Important:** Batching does not automatically save energy if you still send exactly the same bytes. It primarily saves fixed connection-event and radio activation overhead. Selective transmission additionally reduces payload bytes.

# **Updated Phase A — Multimodal, event-driven wearable intelligence**

I would now change Phase A substantially.

The goal is no longer simply to train a tiny activity classifier. We want to build a wearable that:

1. Continuously acquires sensor measurements.
2. Maintains a short history in local memory.
3. Detects meaningful changes or unusual events.
4. Decides whether to retain, discard or transmit sensor windows.
5. Batches selected windows to reduce communication overhead.
6. Uses a tiny INT8 model only where learned inference provides an advantage.

And we retain your SensorLM distillation idea as a separate research experiment.

## **1. First, establish the sensor architecture**

I recommend supporting five primary modalities, following SensorLM's wearable sensor scope.

| Modality         | Channels | Example sampling rate |
| ---------------- | -------- | --------------------- |
| Accelerometer    | 3        | 50 Hz                 |
| Gyroscope        | 3        | 50 Hz                 |
| PPG              | 1–2      | 25–100 Hz             |
| EDA              | 1        | 4 Hz                  |
| Skin temperature | 1        | 1 Hz                  |
| Altimeter        | 1        | 1–5 Hz                |

These are proposed simulation rates, not claimed rates of a particular commercial watch. PPG channel count depends on the sensor configuration.

That gives us 10–11 channels, depending on the PPG configuration.

Don't force all channels into one synchronized high-frequency tensor. Each modality should have its own acquisition rate, timestamp and missing-data indicator.

## **2. Build the data pipeline before the model**

**Multimodal sensor streams**

IMU, PPG, EDA, temperature, altimeter

**Timestamp alignment and preprocessing**

Filtering, resampling, normalization, missing-data masks

**Continuous path**

Rolling buffer and lightweight DSP

**Training path**

Dataset construction and teacher representations

**Event-selection and inference experiments**

The data pipeline must be independent of the model. This lets us compare a rule-based trigger, a statistical trigger and a learned trigger on exactly the same sensor windows.

## **3. Build three competing trigger mechanisms**

Before introducing SensorLM, establish three baselines.

| Trigger         | What it does                                        | Complexity |
| --------------- | --------------------------------------------------- | ---------- |
| Threshold       | Detects values crossing limits                      | Very low   |
| Statistical DSP | Detects variance, RMS, signal changes               | Low        |
| Tiny INT8 model | Learns whether a window contains a meaningful event | Higher     |

All three receive the same sensor data.

Their job is to decide whether a window should be:

- Discarded after processing.
- Retained in the rolling buffer.
- Marked as important.
- Sent to the smartphone.

This gives us a meaningful comparison rather than assuming ML is better than simple signal processing.

## **4. SensorLM distillation — keep this experiment**

There is one important technical detail about SensorLM.

Its published architecture processes 26 derived sensor features over 1,440 minutes (a day), rather than directly consuming arbitrary raw 50–100 Hz sensor windows.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openreview.net\&sz=32)

OpenReview+1



Its five principal modalities include PPG, accelerometry, EDA, skin temperature and altimetry.

Therefore, I would separate the distillation experiment into two paths.

**Track A: Context representation distillation**

**SensorLM teacher**

Minute-level multimodal features

**Knowledge distillation**

Teacher representations and task outputs

**Tiny multimodal student**

Compact temporal model

**Track B: High-frequency event detection**

**Raw sensor windows**

Accelerometer, gyroscope, PPG

**Tiny CNN / TCN**

Event detection and uncertainty estimation

Why separate them?

Because a model trained to understand daily physiological context is not automatically good at detecting a sudden movement within a 2-second window.

We can later investigate whether context representations improve event detection.

**Checkpoint availability:** Google's official [SensorLM repository](https://github.com/Google-Health/consumer-health-research/tree/main/sensorlm?utm_source=chatgpt.com) provides reference code and research resources, but do not make your project dependent on obtaining pretrained weights. Confirm that an appropriate checkpoint is actually available.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



If weights aren't available, we can reproduce a smaller teacher-style training setup using public wearable datasets.

## **5. Dataset strategy**

Don't search for one dataset containing every modality. Build a dataset collection with a common preprocessing interface.

| Dataset                                                                                                                | Useful signals                               |
| ---------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones?utm_source=chatgpt.com) | Accelerometer, gyroscope                     |
| [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring?utm_source=chatgpt.com)           | IMU, heart rate, temperature                 |
| [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection?utm_source=chatgpt.com)     | ACC, BVP, EDA, temperature, ECG, respiration |

Do not blindly merge their labels. Different datasets have different participants, sensor placements, sampling frequencies and annotation protocols.

For initial experiments, use UCI HAR for activity recognition and WESAD for physiological changes.

## **6. Design the buffering and batching mechanism**

This is where your original idea becomes concrete.

I recommend:

- A circular RAM buffer for recent sensor history.
- A configurable pre-event and post-event capture window.
- An event queue for important windows.
- A batch transmitter.
- An urgent-event override.

For example:

**Illustrative transmission policy**

1. **Acquire continuously**

   Keep recent sensor data in a circular buffer.
2. **Detect an event**

   Preserve the preceding 5 seconds and subsequent 2 seconds.
3. **Queue important windows**

   Accumulate non-urgent windows until a batch threshold is reached.
4. **Transmit**

   Send a batch when it reaches a size limit or maximum waiting time.
5. **Urgent override**

   Transmit critical events immediately rather than waiting for the batch.

For the nRF52840, 256 KB RAM is available, with 1 MB flash.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nordicsemi.com\&sz=32)

nordicsemi.com



At the proposed sampling rates, a raw 16-bit multimodal stream would consume approximately 1 KB/s. A 20-second buffer would therefore require roughly 20 KB, before metadata and alignment overhead.

That is feasible in principle, but the final allocation must account for the RTOS, BLE stack, inference tensor arena and firmware stack.

Also, distinguish two things in the experiments:

- Batching reduces transmission-event overhead when it actually reduces the number of radio events.
- Event selection reduces the total amount of data transmitted.

BLE connection scheduling matters: simply grouping application packets does not guarantee fewer radio wakeups.

## **7. The actual Phase A implementation order**

Here is the order I would follow.

## **Phase A roadmap**

0 of 9 completed

0%

**1. Sensor schema**

Define modalities, rates, timestamps, units and missing-data masks.

**2. Dataset pipeline**

Download UCI HAR, PAMAP2 and WESAD; create common window formats.

**3. Buffer simulator**

Implement circular buffering, event retention and batching in Python.

**4. Baseline triggers**

Implement threshold and statistical DSP triggers.

**5. SensorLM teacher experiment**

Investigate available checkpoints and reproduce teacher representations if necessary.

**6. Tiny student model**

Train multimodal temporal CNN/TCN with classification and event-trigger outputs.

**7. Distillation comparison**

Compare conventional training against teacher-guided training.

**8. INT8 export**

Quantize, calibrate and measure model size, RAM and accuracy.

**9. Deployment artifact**

Export the INT8 model and C array for Phase B.

## **8. What Phase A should ultimately produce**

Your output should contain these artifacts:

```
phase-a/
├── datasets/
│   ├── uci_har/
│   ├── pamap2/
│   └── wesad/
│
├── preprocessing/
│   ├── sensor_schema.py
│   ├── alignment.py
│   └── windowing.py
│
├── buffering/
│   ├── ring_buffer.py
│   ├── event_queue.py
│   └── batch_policy.py
│
├── triggers/
│   ├── threshold.py
│   ├── statistical.py
│   └── tinyml.py
│
├── teacher/
│   └── sensorlm_experiment.py
│
├── student/
│   ├── train.py
│   ├── distill.py
│   ├── quantize.py
│   └── evaluate.py
│
└── artifacts/
    ├── model_int8.tflite
    ├── model_data.cc
    └── evaluation_report.json
```

## **9. The experiments that will make this research valuable**

Compare these five configurations:

| Configuration | Transmission policy     | Intelligence     |
| ------------- | ----------------------- | ---------------- |
| Baseline 1    | Continuous streaming    | None             |
| Baseline 2    | Periodic batches        | None             |
| Baseline 3    | Event-triggered batches | DSP              |
| Model 1       | Event-triggered batches | TinyML           |
| Model 2       | Event-triggered batches | Distilled TinyML |

Measure energy, transmitted bytes, number of BLE connection events, missed events, detection latency and accuracy.

This isolates the benefits of batching, event detection and knowledge distillation rather than combining everything into one unexplained improvement.

**My strongest recommendation:** Start Phase A with the sensor schema, dataset pipeline and Python circular-buffer simulator. Do not start model training first. We need to establish what the wearable observes, what constitutes an event, and what information it must retain before deciding what intelligence belongs on the MCU.

Important: We will not train a model that dynamically changes its architecture according to the number of sensors in the first iteration.

Instead:
- Assume the idealized device has the full sensor suite.
- Keep ECG as an on-demand modality.
- Preserve missing-data masks in the schema.
- Test missing modalities later as a robustness experiment.
This avoids making the first model unnecessarily complicated while preserving the ability to study heterogeneous devices later.

6. Final sensor schema decision
I would lock the initial experimental device as follows:
Modality	Channels	Rate
Accelerometer	3	50 Hz
Gyroscope	3	50 Hz
PPG	4 receive channels, optical configuration metadata	50 Hz baseline
ECG	1	250 Hz, on-demand
EDA	1	4 Hz
Temperature	1	1 Hz
Barometer	1	1 Hz
Ambient light	1	1 Hz
GPS	Location/velocity fields	1 Hz when enabled

We will use a fixed idealized sensor configuration for the primary experiments. Missing-data masks remain in the schema for future robustness testing.

One architectural distinction: ECG is a separate on-demand acquisition stream, not a continuously active input to every two-second inference window. GPS is contextual information, not a physiological sensor.

The missing-data states and per-sample validity masks should also be highlighted as a key presentation contribution, because they allow the system to distinguish absent sensors from corrupted or lost measurements.

Approved. Proceed with the Tiny 1D CNN implementation, with these corrections:

1. Use UCI HAR as the initial activity-recognition benchmark with its six classes.
2. Name the primary output `activity_class`. Do not present the derived movement probability as a general health-event or anomaly detector.
3. Keep activity classification and event detection conceptually separate. The DSP trigger engine remains the event-detection baseline for now.
4. Preserve the existing multimodal schema, quality masks and dataset adapters.
5. Keep preprocessing modular so PAMAP2 and WESAD can be evaluated independently later without merging their incompatible label spaces.
6. Use subject-independent train, validation and test splits. Ensure overlapping windows from the same participant cannot leak across partitions.
7. Verify parameter count, MACs, activation memory and model size programmatically. Label latency and energy figures as estimates until measured on hardware or through a validated simulation.
8. Save the trained FP32 model and evaluation results. Do not quantize or modify firmware yet.

Implement the model, training pipeline, evaluation scripts and tests. Run the tests and training, then report actual results and any failures. also pls recontinue installing the wesad dataset now i have cleared sufficient memory