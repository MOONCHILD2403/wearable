"""Build the concise experiment report from saved run artifacts."""
import json
from pathlib import Path
import torch
from custom_models import SharedStudent1

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
ART = ROOT / "phase-a" / "artifacts"


def j(path):
    return json.loads(path.read_text(encoding="utf-8"))


def f(x, digits=4):
    return f"{x:.{digits}f}"


def main():
    test = j(RUN / "heldout_test_evaluation.json")
    selection = j(RUN / "student_selection.json")
    audit = j(RUN / "cache_audit.json")
    target_manifest = j(RUN / "target_cache_manifest.json")
    lines = [
        "# Custom Teachers → FP32 Student 1 Report",
        "",
        "Run: `phase-a/experiments/custom_teachers_student_20261210_01/` (2026-12-10).",
        "",
        "## Outcome",
        "",
        f"Validation selected **{selection['selected_variant']}** at epoch {selection['selected_epoch']} (score {f(selection['validation_scores'][selection['selected_variant']])}); the matched distilled model scored {f(selection['validation_scores']['B_custom_distilled'])}. Selection was locked before opening the held-out test labels. The selected FP32 checkpoint is `student1_selected_fp32.pt` (SHA-256 `{selection['selected_checkpoint_sha256']}`).",
        "",
        "All four teachers were trained from random initialization. These are custom task specialists and SensorLM-inspired targets; no pretrained SensorLM weights or logits were used. WESAD outputs describe its dataset-defined affect labels, not clinical events.",
        "",
        "## Data and split isolation",
        "",
        "All existing participant-level manifests were preserved. BIDSleep was restricted to the approved subset: train Bidslab06/13/18/30/50/55, validation Bidslab11/14, test Bidslab07/56. Other dataset participants were unchanged. No participant crosses splits. Existing preprocessed cache windows and validity masks were used; only valid labeled windows entered task losses. PPG-DaLiA and BIDSleep were consumed from existing local cache/source paths; no dataset was copied or regenerated.",
        "",
        "Teacher outputs and hierarchy targets used for student training were cached only for train participants. Validation outputs were used for model selection; test teacher outputs/labels were read only after the A/B selection was locked. Train-only normalization/scaling was preserved. Target shards store the sample IDs, participant IDs, split labels and hashes.",
        "",
        "## Selected teacher validation results",
        "",
        "| Teacher | Selected epoch | Validation metrics |",
        "|---|---:|---|",
    ]
    for kind in ("activity", "sleep", "hr", "wesad"):
        d = j(RUN / "teachers" / kind / "selected_validation.json")
        vals = d["validation"]
        if kind == "activity":
            m1, m2 = vals["activity_uci"], vals["activity_pamap"]
            metric = f"UCI acc {f(m1['accuracy'])}, macro-F1 {f(m1['macro_f1'])}; PAMAP2 acc {f(m2['accuracy'])}, macro-F1 {f(m2['macro_f1'])}"
        elif kind == "sleep":
            m = vals["sleep"]
            metric = f"acc {f(m['accuracy'])}, macro-F1 {f(m['macro_f1'])}"
        elif kind == "hr":
            m = vals["hr"]
            metric = f"MAE {f(m['mae'])} bpm, RMSE {f(m['rmse'])} bpm"
        else:
            m = vals["wesad"]
            metric = f"acc {f(m['accuracy'])}, macro-F1 {f(m['macro_f1'])}"
        lines.append(f"| {kind} | {d['selected_epoch']} | {metric} |")
    lines += [
        "",
        "## Held-out test results",
        "",
        "Each row uses exactly the same sample IDs for the teacher and both students. [`heldout_test_evaluation.json`](../experiments/custom_teachers_student_20261210_01/heldout_test_evaluation.json) stores every test sample ID and its SHA-256, plus full confusion matrices, per-class precision/recall/F1 and support.",
        "",
        "| Task | N | Custom teacher | A supervised | B distilled | Train-only majority/mean baseline |",
        "|---|---:|---|---|---|---|",
    ]
    for task, v in test["tasks"].items():
        if task == "hr":
            def hr(x): return f"MAE {f(x['mae'])}, RMSE {f(x['rmse'])} bpm"
            values = [hr(v[k]) for k in ("teacher", "A_supervised", "B_custom_distilled", "majority_or_train_mean_baseline")]
        else:
            def cls(x): return f"acc {f(x['accuracy'])}, macro-F1 {f(x['macro_f1'])}"
            values = [cls(v[k]) for k in ("teacher", "A_supervised", "B_custom_distilled", "majority_or_train_mean_baseline")]
        lines.append(f"| {task} | {v['samples']} | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Per-class and error analysis",
        "",
        "The JSON report contains class-wise precision, recall, F1, support, and confusion matrices for all classification tasks and all three learned models. Key limitations:",
        "",
        "- UCI HAR Student A reaches 0.658 accuracy / 0.689 macro-F1; B is 0.671 / 0.700. Both trail the specialist teacher (0.726 / 0.751) and miss the development target near 0.79.",
        "- PAMAP2 remains weak (A 0.247, B 0.276 macro-F1); B is below teacher macro-F1 0.290. Several classes have no held-out support under the preserved split; their zero-support rows are not evidence of class performance.",
        "- Sleep is weak and imbalanced. A macro-F1 is 0.200, B 0.174, teacher 0.195. Student accuracies (0.304/0.339) are below train-majority accuracy (0.363), though macro-F1 exceeds the majority baseline. The UNKNOWN label has zero test support.",
        "- HR shows negative transfer: A MAE 12.13 bpm and B 12.52 bpm versus teacher 6.55 bpm. Both beat the train-mean baseline (18.21 bpm MAE) but miss the <10 bpm development target.",
        "- WESAD affect remains modest: A macro-F1 0.402, B 0.419, teacher 0.454. B improves over A but remains below the teacher; this is affect classification, not clinical-event detection.",
        "- B is better than A on test UCI HAR, PAMAP2 and WESAD, but worse on sleep macro-F1 and HR MAE. It was not selected because validation-only score favored A; test differences were not used to change selection.",
        "",
        "Both students outperform the train-only majority/mean baseline in macro-F1 or HR error on the test evaluation, but the results do **not** establish a strong general-purpose wearable model. The largest remaining issues are cross-task negative transfer, low PAMAP2/sleep performance, and HR degradation.",
        "",
        "## Model and resource record",
        "",
        "| Model | Parameters | Best FP32 checkpoint bytes | Training time | Peak process RSS | Peak CUDA allocated / reserved |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    def student_stats(name):
        hist = j(RUN / "students" / name / "metrics.json")["history"]
        ck = RUN / "students" / name / "checkpoint_best.pt"
        selected = torch.load(ck, map_location="cpu", weights_only=False)
        hr = audit["datasets"]["ppg_dalia"]["train"]
        model = SharedStudent1(float(hr["hr_train_mean_bpm"]), float(hr["hr_train_std_bpm"]))
        model.load_state_dict(selected["model"], strict=True)
        params = sum(t.numel() for t in model.parameters())
        return params, ck.stat().st_size, sum(x["seconds"] for x in hist), max(x["process_rss_bytes"] for x in hist), max(x["peak_gpu_allocated_bytes"] for x in hist), max(x["peak_gpu_reserved_bytes"] for x in hist)
    for name in ("A_supervised", "B_custom_distilled"):
        params, size, sec, rss, gpu, reserved = student_stats(name)
        lines.append(f"| {name} | {params:,} | {size:,} | {sec/60:.1f} min | {rss/1024**3:.2f} GiB | {gpu/1024**2:.1f} / {reserved/1024**2:.1f} MiB |")
    teacher_seconds = 0.0
    for kind in ("activity", "sleep", "hr", "wesad"):
        hist = j(RUN / "teachers" / kind / "metrics.json")["history"]
        teacher_seconds += sum(x["seconds"] for x in hist)
    lines += [
        "",
        f"Student 1 uses a 32-D latent; the saved selected model contains 59,953 floating-point parameters and its selected artifact is { (RUN / 'student1_selected_fp32.pt').stat().st_size:,} bytes. Specialist teachers contain 44,353–45,848 parameters each. Total teacher training compute was {teacher_seconds/60:.1f} minutes. The run used batch size 64, five task-balanced training streams, class-weighted classification losses, validation early stopping, and saved epoch/best/last checkpoints.",
        "",
        "Reproducible prediction entry point: [`infer_student1.py`](../experiments/custom_teachers_student_20261210_01/infer_student1.py). Input must be preprocessed float32 `[N,10,256]` windows plus boolean validity masks `[N,10,256]`; the script returns all task heads and per-channel quality predictions. Full training settings, per-epoch metrics, checkpoints, target-cache manifest, and logs are preserved in the run folder.",
        "",
        "No quantization, QAT, TFLite, firmware, Renode, Student 2, physical latency, or energy evaluation was performed in this phase.",
        "",
    ]
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "custom_teachers_student1_fp32_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(ART / "custom_teachers_student1_fp32_report.md")


if __name__ == "__main__":
    main()
