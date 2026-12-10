"""Bundle prior/current student metrics and hashes of supplemental sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PHASE_A=ROOT/"phase-a"


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def main():
    paths=[
        "phase-a/artifacts/quantization_report.json",
        "phase-a/artifacts/slip_distillation_report.json",
        "phase-a/artifacts/slip_distillation_training.json",
        "phase-a/artifacts/slip_multitask_quantization_report.json",
        "phase-a/student/model_int8.h",
        "phase-a/student/quantize.py",
        "phase-a/student/evaluate_quantized.py",
        "phase-a/student/evaluate_multitask_int8.py",
        "phase-a/student/qat_multitask.py",
    ]
    hashes=[]
    for rel in paths:
        p=ROOT/rel
        hashes.append({"path":rel,"size_bytes":p.stat().st_size,"sha256":sha256(p)})
    out_hash=OUT/"supplemental_artifact_hashes.json"
    out_metrics=OUT/"student_experiment_metrics.json"
    for p in (out_hash,out_metrics):
        if p.exists():raise FileExistsError(p)
    existing=json.loads((PHASE_A/"artifacts"/"slip_distillation_report.json").read_text(encoding="utf-8"))
    training=json.loads((PHASE_A/"artifacts"/"slip_distillation_training.json").read_text(encoding="utf-8"))
    current=json.loads((PHASE_A/"artifacts"/"slip_multitask_quantization_evaluation.json").read_text(encoding="utf-8"))
    qat=json.loads((PHASE_A/"artifacts"/"slip_multitask_qat_report.json").read_text(encoding="utf-8"))
    cnn=json.loads((PHASE_A/"artifacts"/"student_evaluation_report.json").read_text(encoding="utf-8"))
    cnn_eval=json.loads((OUT/"cnn_teacher_evaluation.json").read_text(encoding="utf-8"))
    cnn_i8=json.loads((PHASE_A/"artifacts"/"quantization_report.json").read_text(encoding="utf-8"))
    metrics={"seed42_locked_participant_manifests":str(PHASE_A/"artifacts"/"participant_split_manifests.json"),
        "historical_matched_student_variants":{"source_report":str(PHASE_A/"artifacts"/"slip_distillation_report.json"),
            "training_report":str(PHASE_A/"artifacts"/"slip_distillation_training.json"),
            "variants":existing["variants"],"resources":existing["resource_summary"],
            "epochs":8,"batch_size":128,"optimizer":"AdamW lr 8e-4, weight_decay 1e-4",
            "seed_for_model_and_shuffle":2026,"participant_manifest_seed":42},
        "current_multitask_qat_same_window_fp32_int8":current,
        "qat_run":qat,
        "original_uci_har_cnn":{"fp32_test":cnn_eval["splits"]["test"]["metrics"],
            "fp32_validation":cnn_eval["splits"]["validation"]["metrics"],
            "int8_test":cnn_i8["test_evaluation"]["int8"],"parameter_count":cnn["model_resources"]["parameter_count"],
            "tflite_bytes":cnn_i8["tflite_file_size_bytes"]},
        "new_student_experiments":{"A":"reused existing supervised baseline; not retrained in this audit",
            "B":"reused existing SLIP-distilled baseline; not retrained in this audit",
            "C":"deferred pending user confirmation after audit evidence",
            "D":"deferred; requires C and user confirmation"}}
    out_hash.write_text(json.dumps({"artifacts":hashes},indent=2)+"\n",encoding="utf-8")
    out_metrics.write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print("supplemental hashes",len(hashes),"student metric groups",list(metrics))


if __name__=="__main__":main()
