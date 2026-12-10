"""Compare FP32 student and strict INT8 TFLite on the same held-out shards."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import torch

HERE = Path(__file__).resolve().parent
PHASE_A = HERE.parent
ROOT = PHASE_A.parent
sys.path.insert(0, str(HERE))
from evaluate_distilled import _classification, _load_student, ACTIVITY_NAMES, SLEEP_NAMES
from train_multitask import _load, _shards
from quantize_multitask import MODEL_PATH, REPORT_PATH, load_state, make_model

OUT = PHASE_A / "artifacts" / "slip_multitask_quantization_evaluation.json"


def _quantize(value, detail):
    scale, zero = detail["quantization"]
    return np.clip(np.rint(value / scale + zero), -128, 127).astype(np.int8)


def _dequantize(value, detail):
    scale, zero = detail["quantization"]
    return (value.astype(np.float32) - zero) * scale


def evaluate():
    torch.set_num_threads(1)
    qat_report = PHASE_A / "artifacts" / "slip_multitask_qat_report.json"
    qat_weights = HERE / "checkpoints" / "slip_multitask_distilled_qat.weights.h5"
    qat_selected = qat_report.exists() and json.loads(qat_report.read_text(encoding="utf-8")).get("qat_selected_by_validation", False)
    if qat_selected:
        _, state = load_state(HERE / "checkpoints" / "slip_multitask_distilled.pt")
        fp32 = make_model(state)
        fp32.load_weights(qat_weights)
        fp32_source = str(qat_weights)
    else:
        fp32 = _load_student("distilled")
        fp32_source = str(HERE / "checkpoints" / "slip_multitask_distilled.pt")
    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH), num_threads=1)
    interpreter.allocate_tensors()
    inputs = {"signal" if "signal" in d["name"] else "valid": d for d in interpreter.get_input_details()}
    outputs = {"uci_har": None, "pamap2": None, "sleep": None, "heart_rate": None}
    for detail in interpreter.get_output_details():
        shape = tuple(detail["shape"])
        if shape == (1, 6): outputs["uci_har"] = detail
        elif shape == (1, 18): outputs["pamap2"] = detail
        elif shape == (1, 5): outputs["sleep"] = detail
        elif shape == (1, 1): outputs["heart_rate"] = detail
    if any(v is None for v in outputs.values()):
        raise RuntimeError("TFLite outputs do not match the four task heads")
    accum = {k: {"y": [], "fp": [], "q": []} for k in outputs}
    errors = {k: [] for k in outputs}
    input_saturation = {k: 0 for k in inputs}
    input_total = {k: 0 for k in inputs}
    with torch.inference_mode():
        for dataset in ("uci_har", "pamap2", "bidsleep", "ppg_dalia", "wesad"):
            for path in sorted((ROOT / "cache" / "slip_emb" / dataset / "test").glob("*/*.npz")):
                data = _load(path)
                n = len(data["signal"])
                # Compute FP32 outputs in moderate batches, matching these exact windows.
                fp_outputs = {k: [] for k in outputs}
                for start in range(0, n, 128):
                    end = min(n, start + 128)
                    if qat_selected:
                        result = fp32([data["signal"][start:end].numpy(), data["valid"][start:end].numpy()], training=False)
                        fp_outputs["uci_har"].append(result[0].numpy())
                        fp_outputs["pamap2"].append(result[1].numpy())
                        fp_outputs["sleep"].append(result[2].numpy())
                        fp_outputs["heart_rate"].append(result[3].numpy())
                    else:
                        result = fp32(data["signal"][start:end], data["valid"][start:end])
                        fp_outputs["uci_har"].append(result["activity"]["uci_har"].numpy())
                        fp_outputs["pamap2"].append(result["activity"]["pamap2"].numpy())
                        fp_outputs["sleep"].append(result["sleep"].numpy())
                        fp_outputs["heart_rate"].append(result["heart_rate"].numpy()[:, None])
                fp_outputs = {k: np.concatenate(v) if v else np.empty((0,)) for k, v in fp_outputs.items()}
                task_mask = {
                    "uci_har": data["targets"]["activity_uci_har_mask"].numpy().astype(bool),
                    "pamap2": data["targets"]["activity_pamap2_mask"].numpy().astype(bool),
                    "sleep": data["targets"]["sleep_mask"].numpy().astype(bool),
                    "heart_rate": data["targets"]["heart_rate_mask"].numpy().astype(bool),
                }
                for i in range(n):
                    values = {"signal": data["signal"][i].numpy()[None, ...],
                              "valid": data["valid"][i].numpy()[None, ...]}
                    for key, detail in inputs.items():
                        source = values[key]
                        quant = _quantize(source, detail)
                        input_total[key] += source.size
                        input_saturation[key] += int(np.count_nonzero((quant == -128) | (quant == 127)))
                        interpreter.set_tensor(detail["index"], quant)
                    interpreter.invoke()
                    quant_outputs = {k: _dequantize(interpreter.get_tensor(d["index"]), d).reshape(-1)
                                     for k, d in outputs.items()}
                    for task in outputs:
                        if not task_mask[task][i]:
                            continue
                        target_key = ("activity_" + task if task in ("uci_har", "pamap2") else task)
                        y = data["targets"][target_key][i].item()
                        fp_value = fp_outputs[task][i].reshape(-1)
                        q_value = quant_outputs[task]
                        if task in ("uci_har", "pamap2", "sleep"):
                            accum[task]["y"].append(int(y))
                            accum[task]["fp"].append(int(np.argmax(fp_value)))
                            accum[task]["q"].append(int(np.argmax(q_value)))
                        else:
                            accum[task]["y"].append(float(y))
                            accum[task]["fp"].append(float(fp_value[0]))
                            accum[task]["q"].append(float(q_value[0]))
                            errors[task].append(float(q_value[0] - fp_value[0]))
                del data
    result = {"held_out_split": "test", "fp32_checkpoint": fp32_source,
              "same_windows_for_fp32_and_int8": True,
              "tasks": {}, "input_saturation_fraction": {k: input_saturation[k] / max(1, input_total[k]) for k in inputs}}
    for task, values in accum.items():
        if not values["y"]:
            result["tasks"][task] = {"samples": 0, "reason": "no valid held-out targets"}
            continue
        if task in ("uci_har", "pamap2", "sleep"):
            names = ACTIVITY_NAMES[task] if task in ACTIVITY_NAMES else SLEEP_NAMES
            fp_metrics = _classification(values["y"], values["fp"], names)
            int8_metrics = _classification(values["y"], values["q"], names)
            agreement = float(np.mean(np.asarray(values["fp"]) == np.asarray(values["q"])))
            result["tasks"][task] = {"samples": len(values["y"]), "fp32": fp_metrics,
                                     "int8": int8_metrics, "prediction_agreement": agreement,
                                     "accuracy_delta": int8_metrics["accuracy"] - fp_metrics["accuracy"],
                                     "macro_f1_delta": int8_metrics["macro_f1"] - fp_metrics["macro_f1"]}
        else:
            y, p, q = map(np.asarray, (values["y"], values["fp"], values["q"]))
            result["tasks"][task] = {
                "samples": len(y),
                "fp32_mae": float(np.mean(np.abs(p-y))), "fp32_rmse": float(np.sqrt(np.mean((p-y)**2))),
                "int8_mae": float(np.mean(np.abs(q-y))), "int8_rmse": float(np.sqrt(np.mean((q-y)**2))),
                "prediction_agreement_within_1_bpm": float(np.mean(np.abs(q-p) <= 1.0)),
                "quantization_error_mae_vs_fp32": float(np.mean(np.abs(q-p))),
                "quantization_error_max_abs_vs_fp32": float(np.max(np.abs(q-p))),
            }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
