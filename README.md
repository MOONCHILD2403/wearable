# SensorLM: Learning the Language of Wearable Sensors ⌚🧠

A local experimental demonstration inspired by Google Research's paper **"SensorLM: Learning the Language of Wearable Sensors"** (NeurIPS 2025). This package is not Google's reference implementation and does not include pretrained SensorLM weights.

> **Research status (2026-11-28):** Stage 1 repository and dataset audit is complete. The local `sensorlm/` modules initialize randomly and include synthetic-data helpers; they must not be treated as a pretrained teacher or used to claim SensorLM distillation. The existing UCI HAR, PAMAP2, and WESAD datasets and adapters are already present and should be reused. See [the suitability report](phase-a/artifacts/research_dataset_suitability_report.md) and [STATUS.md](STATUS.md) before continuing to Stage 2.

> **Blog Post Reference:** [Google Research Blog: SensorLM](https://research.google/blog/sensorlm-learning-the-language-of-wearable-sensors/)

---

## 📌 Project Overview

The official **SensorLM** is a family of multimodal sensor-language foundation models. This repository only contains a local experimental demo; it does not provide the official model, pretrained weights, or validated SensorLM zero-shot results.

The local package provides an experimental PyTorch demo with generated example signals and randomly initialized weights. It is not an implementation verified against the official pretrained SensorLM, so its predictions are not evidence of SensorLM performance.

---

## 🏗️ Architecture

```
   [ Continuous Wearable Sensor Signals ]
(3-Axis Accel, Heart Rate / PPG, Skin Temp)
                     │
       1D Conv-Patch Encoder Layer
                     │
        Temporal Transformer Encoder
                     │
        Cross-Modal Projection Layer
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
  Contrastive Head       Generative Decoder
(Zero-Shot Activity)     (Natural Language)
```

1. **Multimodal Wearable Sensor Encoder (`sensorlm/encoder.py`)**: 
   Transforms multi-channel continuous 1D sensor streams (60-second window at 10 Hz) into discrete temporal patch tokens via 1D Conv projection and Transformer self-attention.
2. **Cross-Modal Projection (`sensorlm/projection.py`)**: 
   Maps continuous sensor patch embeddings into a shared multimodal space aligned with text representations.
3. **Contrastive Zero-Shot Head (`sensorlm/contrastive.py`)**: 
   Measures cosine similarity between sensor embeddings and candidate text activity prompts for zero-shot Human Activity Recognition (HAR).
4. **Generative Language Decoder (`sensorlm/decoder.py`)**: 
   Auto-regressively decodes natural language captions conditioned on sensor patch tokens.

---

## 🚀 Quick Start & Usage

### 1. Standalone Inferencing Script
Run the main inference demo across 5 simulated wearable activity scenarios (*Running*, *Walking*, *Resting*, *Sleeping*, *Workout*):

```bash
python inference.py
```

### 2. Interactive Terminal Dashboard
Run the interactive demo to select activity scenarios, view live physiological sensor stats, and run real-time predictions:

```bash
python interactive_demo.py
```

### 3. Run Automated Tests
Run the unit and integration test suite:

```bash
python test_sensorlm.py
```

---

## 💻 Project Structure

```
d:/web projects/wearable/
├── sensorlm/
│   ├── __init__.py           # Package exports
│   ├── config.py             # Model configuration hyper-parameters
│   ├── encoder.py            # 1D Conv-Patch Sensor Encoder
│   ├── projection.py         # Cross-Modal Projection Layer
│   ├── decoder.py            # Causal Transformer Decoder & Domain Tokenizer
│   ├── contrastive.py        # Zero-Shot Activity Classifier
│   ├── model.py              # SensorLM unified model
│   └── synthetic_data.py     # Realistic Wearable Sensor Data Generator
├── inference.py              # Standalone inference entry point
├── interactive_demo.py       # Rich terminal interactive presentation demo
├── test_sensorlm.py          # PyTorch unit test suite
└── README.md                 # Documentation & Presentation Guide
```

---

## 🎓 Teacher Presentation Guide (How to Explain SensorLM)

When demonstrating this project to your teacher, highlight these 4 key talking points:

1. **The Core Problem**: Traditional wearable models only output single class labels (e.g. "Activity 3"). SensorLM bridges sensor signals with natural language so users can read human-understandable summaries of their health and activity.
2. **Multimodal Patch Encoding**: Explain how 60 seconds of 5-channel continuous data (600 time steps) are divided into temporal patch tokens (like Vision Transformers for images, but applied to 1D continuous time series).
3. **Zero-Shot Learning**: Point out how the model matches sensor embeddings against text prompts without needing dedicated task retraining.
4. **Generative Captioning**: Show how the model synthesizes statistical, structural, and semantic insights to output captions like:
   > *"SensorLM Analysis: The user is in a high-intensity exertion / running state. Recorded elevated heart rate averaging 148.5 bpm (peak 164.8 bpm). Accelerometer motion magnitude variance is 0.654 g with a mean skin temperature of 34.5°C."*
