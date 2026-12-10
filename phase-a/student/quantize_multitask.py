"""Convert the selected SLIP multitask student to strict full integer TFLite."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import torch

HERE = Path(__file__).resolve().parent
PHASE_A = HERE.parent
ROOT = PHASE_A.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE_A))
from multitask_model import MultitaskWearableStudent
from train_multitask import ACTIVITY_CLASSES, _shards

CHECKPOINT = HERE / "checkpoints" / "slip_multitask_distilled.pt"
MODEL_PATH = HERE / "slip_multitask_int8.tflite"
REPORT_PATH = PHASE_A / "artifacts" / "slip_multitask_quantization_report.json"
OUTPUT_NAMES = ["activity_uci_har", "activity_pamap2", "sleep", "heart_rate"]
CALIBRATION_PARTICIPANTS: dict[str, set[str]] = {}


class FakeQuant(tf.keras.layers.Layer):
    def __init__(self, bounds: float, **kwargs):
        super().__init__(**kwargs)
        self.bounds = float(max(bounds, 1e-6))

    def call(self, x):
        return tf.quantization.fake_quant_with_min_max_vars(
            x, min=-self.bounds, max=self.bounds, num_bits=8, narrow_range=False)


class GroupNorm(tf.keras.layers.Layer):
    def __init__(self, groups: int, epsilon: float = 1e-5, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups
        self.epsilon = epsilon

    def build(self, input_shape):
        self.channels = int(input_shape[-1])
        self.gamma = self.add_weight(name="gamma", shape=(self.channels,), initializer="ones")
        self.beta = self.add_weight(name="beta", shape=(self.channels,), initializer="zeros")

    def call(self, inputs):
        x = tf.reshape(inputs, [tf.shape(inputs)[0], tf.shape(inputs)[1],
                                self.groups, self.channels // self.groups])
        mean = tf.reduce_mean(x, axis=[1, 3], keepdims=True)
        variance = tf.reduce_mean(tf.square(x - mean), axis=[1, 3], keepdims=True)
        x = (x - mean) * tf.math.rsqrt(variance + self.epsilon)
        x = tf.reshape(x, tf.shape(inputs))
        return x * self.gamma + self.beta


def _gelu(x):
    # TFLM in the pinned Zephyr revision has no GELU kernel. This standard
    # sigmoid approximation lowers to LOGISTIC and MUL, which TFLM supports.
    return x * tf.math.sigmoid(1.702 * x)


def make_model(state, fakequant_ranges=None):
    fakequant_ranges = fakequant_ranges or {}
    def fq(name, x):
        bound = fakequant_ranges.get(name)
        return FakeQuant(bound, name="fq_" + name)(x) if bound is not None else x

    signal = tf.keras.Input((10, 256), name="signal", dtype=tf.float32)
    valid = tf.keras.Input((10, 256), name="valid", dtype=tf.float32)
    # Encode the binary mask across most of the signed input range so that
    # the converter cannot collapse its 0/1 resolution into the sensor range.
    valid_scaled = tf.keras.layers.Rescaling(127.0, name="valid_scale")(valid)
    valid_unit = tf.keras.layers.Rescaling(1.0 / 127.0, name="valid_unscale")(valid_scaled)
    masked = tf.keras.layers.Multiply()([signal, valid_unit])
    x = tf.keras.layers.Concatenate(axis=1)([masked, valid_unit])
    x = fq("input_concat", x)
    x = tf.keras.layers.Permute((2, 1))(x)
    x = fq("input_transpose", x)
    conv = tf.keras.layers.Conv1D(48, 7, strides=2, padding="valid", use_bias=False, name="conv1")
    x = tf.keras.layers.ZeroPadding1D(3)(x)
    x = conv(x)
    x = fq("conv1", x)
    conv.set_weights([state["encoder.0.weight"].detach().cpu().numpy().transpose(2, 1, 0)])
    norm = GroupNorm(8, name="gn1")
    x = norm(x)
    norm.set_weights([state["encoder.1.weight"].detach().cpu().numpy(), state["encoder.1.bias"].detach().cpu().numpy()])
    x = fq("gn1", x)
    x = tf.keras.layers.Lambda(_gelu, name="gelu1")(x)
    x = fq("gelu1", x)
    conv = tf.keras.layers.Conv1D(64, 5, strides=2, padding="valid", use_bias=False, name="conv2")
    x = tf.keras.layers.ZeroPadding1D(2)(x)
    x = conv(x)
    x = fq("conv2", x)
    conv.set_weights([state["encoder.3.weight"].detach().cpu().numpy().transpose(2, 1, 0)])
    norm = GroupNorm(8, name="gn2")
    x = norm(x)
    norm.set_weights([state["encoder.4.weight"].detach().cpu().numpy(), state["encoder.4.bias"].detach().cpu().numpy()])
    x = fq("gn2", x)
    x = tf.keras.layers.Lambda(_gelu, name="gelu2")(x)
    x = fq("gelu2", x)
    conv = tf.keras.layers.Conv1D(96, 3, strides=2, padding="valid", use_bias=False, name="conv3")
    x = tf.keras.layers.ZeroPadding1D(1)(x)
    x = conv(x)
    x = fq("conv3", x)
    conv.set_weights([state["encoder.6.weight"].detach().cpu().numpy().transpose(2, 1, 0)])
    norm = GroupNorm(8, name="gn3")
    x = norm(x)
    norm.set_weights([state["encoder.7.weight"].detach().cpu().numpy(), state["encoder.7.bias"].detach().cpu().numpy()])
    x = fq("gn3", x)
    x = tf.keras.layers.Lambda(_gelu, name="gelu3")(x)
    x = fq("gelu3", x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = fq("pool", x)
    dense = tf.keras.layers.Dense(128, name="shared_dense")
    x = dense(x)
    dense.set_weights([state["encoder.11.weight"].detach().cpu().numpy().T,
                       state["encoder.11.bias"].detach().cpu().numpy()])
    x = fq("dense", x)
    x = tf.keras.layers.Lambda(_gelu, name="gelu_shared")(x)
    x = fq("gelu_shared", x)
    outputs = []
    for key in OUTPUT_NAMES:
        layer = "activity_heads." + key.removeprefix("activity_") if key.startswith("activity_") else (
            "sleep_head" if key == "sleep" else "hr_head")
        units = state[f"{layer}.bias"].numel()
        dense = tf.keras.layers.Dense(units, name=key)
        outputs.append(dense(x))
        dense.set_weights([state[f"{layer}.weight"].detach().cpu().numpy().T,
                           state[f"{layer}.bias"].detach().cpu().numpy()])
        outputs[-1] = fq(key, outputs[-1])
    return tf.keras.Model([signal, valid], outputs, name="slip_multitask_student")


def load_state(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = MultitaskWearableStudent(ACTIVITY_CLASSES)
    model.load_state_dict(saved["state_dict"])
    return model, model.state_dict()


def representative(limit: int):
    paths = []
    for dataset in ("uci_har", "pamap2", "bidsleep", "ppg_dalia", "wesad"):
        paths.extend(sorted(p for p in _shards("train") if p.parents[2].name == dataset))
    rng = np.random.default_rng(20261208)
    selected = []
    datasets = ("uci_har", "pamap2", "bidsleep", "ppg_dalia", "wesad")
    counts = [limit // len(datasets) + (i < limit % len(datasets)) for i in range(len(datasets))]
    for dataset, per_dataset in zip(datasets, counts):
        source = [p for p in paths if p.parents[2].name == dataset]
        samples = []
        grouped = {}
        for path in source:
            grouped.setdefault(path.parents[0].name, []).append(path)
        participants = sorted(grouped)
        quotas = {pid: per_dataset // max(1, len(participants)) for pid in participants}
        for pid in participants[:per_dataset % max(1, len(participants))]:
            quotas[pid] += 1
        for pid, quota in quotas.items():
            remaining = quota
            files = list(grouped[pid])
            rng.shuffle(files)
            for path in files:
                if remaining <= 0:
                    break
                with np.load(path, allow_pickle=False) as data:
                    signal = data["signal"]
                    mask = np.unpackbits(data["valid_mask_packed"], axis=1, count=2560).reshape(-1, 10, 256)
                    take = min(remaining, len(signal))
                    ids = rng.choice(len(signal), take, replace=False)
                    samples.extend((signal[i].astype(np.float32), mask[i].astype(np.float32)) for i in ids)
                    remaining -= take
                    CALIBRATION_PARTICIPANTS.setdefault(dataset, set()).add(pid)
        if len(samples) > per_dataset:
            inds = rng.choice(len(samples), per_dataset, replace=False)
            samples = [samples[i] for i in inds]
        selected.extend(samples)
    if len(selected) > limit:
        ids = rng.choice(len(selected), limit, replace=False)
        selected = [selected[i] for i in ids]
    # Keras 3 exports the ConcreteFunction arguments alphabetically (valid,
    # signal), even though the Functional input list is (signal, valid).
    for signal, mask in selected:
        yield [mask[None, ...], signal[None, ...]]


def convert(checkpoint=CHECKPOINT, representative_count=512):
    CALIBRATION_PARTICIPANTS.clear()
    baseline, state = load_state(Path(checkpoint))
    qat_weights = HERE / "checkpoints" / "slip_multitask_distilled_qat.weights.h5"
    qat_report = PHASE_A / "artifacts" / "slip_multitask_qat_report.json"
    use_qat = qat_weights.exists() and qat_report.exists() and json.loads(qat_report.read_text(encoding="utf-8")).get("qat_selected_by_validation", False)
    qat_ranges = None
    if use_qat:
        qat_ranges = json.loads((PHASE_A / "artifacts" / "slip_multitask_qat_ranges.json").read_text(encoding="utf-8"))["ranges_abs_symmetric"]
    keras_model = make_model(state, qat_ranges)
    if use_qat:
        keras_model.load_weights(qat_weights)
        reference_model = make_model(state)
        reference_model.load_weights(qat_weights)
    else:
        reference_model = None
    # Check that conversion has not changed the reference float graph.
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    calibration_sample = next(representative(1))
    sample = [calibration_sample[1], calibration_sample[0]]
    actual = keras_model(sample, training=False)
    if reference_model is not None:
        reference_values = reference_model(sample, training=False)
    else:
        with torch.no_grad():
            reference = baseline(torch.from_numpy(sample[0]), torch.from_numpy(sample[1]))
    float_errors = {}
    for i, key in enumerate(OUTPUT_NAMES):
        value = actual[i].numpy()
        if reference_model is not None:
            expected = reference_values[i].numpy()
        else:
            expected = reference["activity"][key.removeprefix("activity_")].numpy() if key.startswith("activity_") else (
                reference["sleep"].numpy() if key == "sleep" else reference["heart_rate"].numpy()[:, None])
        float_errors[key] = float(np.max(np.abs(value - expected)))
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative(representative_count)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_bytes = converter.convert()
    MODEL_PATH.write_bytes(model_bytes)
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    details = {"inputs": interpreter.get_input_details(), "outputs": interpreter.get_output_details()}
    ops = [op["op_name"] for op in interpreter._get_ops_details() if op["op_name"] != "DELEGATE"]
    tensor_details = [{"name": d["name"], "shape": d["shape"].tolist(), "dtype": str(d["dtype"]),
                       "scale": float(d["quantization"][0]), "zero_point": int(d["quantization"][1])}
                      for d in details["inputs"] + details["outputs"]]
    tensor_by_index = {int(d["index"]): str(d["dtype"]) for d in interpreter.get_tensor_details()}
    operator_details = []
    for op in interpreter._get_ops_details():
        if op["op_name"] == "DELEGATE":
            continue
        input_types = sorted({tensor_by_index.get(int(i), "unknown") for i in op["inputs"] if int(i) >= 0})
        output_types = sorted({tensor_by_index.get(int(i), "unknown") for i in op["outputs"] if int(i) >= 0})
        operator_details.append({"op": op["op_name"], "input_types": input_types, "output_types": output_types})
    gelu_x = np.linspace(-10.0, 10.0, 200001, dtype=np.float32)
    gelu_exact = 0.5 * gelu_x * (1.0 + tf.math.erf(gelu_x / np.sqrt(2.0)).numpy())
    gelu_approx = gelu_x / (1.0 + np.exp(-1.702 * gelu_x))
    manifest = json.loads((PHASE_A / "artifacts" / "participant_split_manifests.json").read_text(encoding="utf-8"))
    train_participants = {dataset: manifest["datasets"][dataset]["splits"]["train"] for dataset in ("uci_har", "pamap2", "bidsleep", "ppg_dalia", "wesad")}
    conv_macs = 128*48*20*7 + 64*64*48*5 + 32*96*64*3 + 96*128 + 128*(6+18+5+1)
    report = {"checkpoint": str(Path(checkpoint)), "checkpoint_sha256": __import__("hashlib").sha256(Path(checkpoint).read_bytes()).hexdigest(),
              "quantization_aware_finetune": use_qat,
              "qat_weights": str(qat_weights) if use_qat else None,
              "gelu_approximation": "x * sigmoid(1.702*x); replaces unsupported TFLite GELU builtin",
              "gelu_scalar_max_abs_error_on_minus10_to10": float(np.max(np.abs(gelu_exact - gelu_approx))),
              "representative_count": representative_count, "representative_splits": ["train"],
              "representative_participants_by_dataset": {k: sorted(v) for k, v in CALIBRATION_PARTICIPANTS.items()},
              "train_participants_by_dataset": train_participants,
              "float_reference_max_abs_error": float_errors, "model_file": str(MODEL_PATH),
              "model_size_bytes": len(model_bytes), "operators": ops,
              "tensor_details": tensor_details, "operator_details": operator_details,
              "quantized_operators": len(ops), "float_operators": sum("float32" in o["input_types"] or "float32" in o["output_types"] for o in operator_details),
              "trained_parameter_count": sum(p.numel() for p in baseline.parameters()),
              "deployed_parameter_count_including_heads": sum(p.numel() for n, p in baseline.named_parameters() if not n.startswith("embedding_projection.")),
              "macs_per_window": conv_macs}
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--representative-count", type=int, default=512)
    args = parser.parse_args()
    print(json.dumps(convert(args.checkpoint, args.representative_count), indent=2))
