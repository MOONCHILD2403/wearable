"""Render the requested audit/evaluation reports without modifying source artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PHASE_A = ROOT / "phase-a"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def ensure_new(path: Path):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")


def main():
    for name in ("AUDIT_REPORT.md", "TEACHER_EVALUATION.md", "SLIP_ADAPTATION_REPORT.md",
                 "STUDENT_EXPERIMENTS.md", "EXPERIMENT_LOG.csv", "README.md"):
        if (OUT / name).exists():
            raise FileExistsError(f"Refusing to overwrite {OUT / name}; choose a new run_id")
    static = load("static_audit_final.json")
    cache = load("cache_semantic_audit.json")
    cnn = load("cnn_teacher_evaluation.json")
    linear = load("teacher_linear_probe_metrics.json")
    mlp = load("frozen_slip_mlp_pilot_metrics.json")
    distill = json.loads((PHASE_A / "artifacts" / "slip_distillation_report.json").read_text(encoding="utf-8"))
    qt_eval = json.loads((PHASE_A / "artifacts" / "slip_multitask_quantization_evaluation.json").read_text(encoding="utf-8"))
    cnn_int8 = json.loads((PHASE_A / "artifacts" / "quantization_report.json").read_text(encoding="utf-8"))
    baseline_cnn = json.loads((PHASE_A / "artifacts" / "student_evaluation_report.json").read_text(encoding="utf-8"))
    inventory = static["artifact_inventory"]
    hashes = {row["path"]: row.get("sha256", "MISSING") for row in inventory}
    datasets = static["cache"]["datasets"]

    audit = [
        "# SLIP Teacher and Student Artifact Audit",
        "",
        f"Run ID: `{OUT.name}`. Seed: **42**. The audit reused existing local data, checkpoints and embeddings. It did not retrain the original CNN, alter SLIP, regenerate caches, or change existing student/deployment artifacts.",
        "",
        "## Artifact inventory and hashes",
        "",
        "SHA-256 values below were computed by streaming files in 8 MiB blocks. The 2.28 GB SLIP checkpoint was hashed without loading it into RAM. The full inventory with sizes and hashes is also machine-readable in [`static_audit_final.json`](static_audit_final.json). Cache shards are validated structurally/semantically; only the listed representative shard has a SHA-256 in this inventory.",
        "",
        "| Artifact | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for row in inventory:
        audit.append(f"| `{row['path']}` | {row.get('size_bytes', 'missing')} | `{row.get('sha256', 'MISSING')}` |")
    audit += [
        "",
        "## Cache and split integrity",
        "",
        f"The cache extraction manifest reports `{static['cache']['status_from_extraction_report']}`. Independent marker/shard checks found **{static['cache']['total_windows']:,} windows / {static['cache']['total_shards']:,} shards**, with **{len(static['cache']['completeness_errors'])} completeness errors**; the semantic scan checked every shard and found **{cache['errors'].__len__()} errors**.",
        "",
        "| Dataset | Participants train/val/test | Windows train/val/test | Total |",
        "|---|---:|---:|---:|",
    ]
    for dataset, record in datasets.items():
        ps = record["participants_by_split"]; ws = record["windows_by_split"]
        audit.append(f"| {dataset} | {ps['train']}/{ps['validation']}/{ps['test']} | {ws['train']:,}/{ws['validation']:,}/{ws['test']:,} | {record['total_windows']:,} |")
    audit += [
        "",
        "The seed-42 participant manifest and cache participant/split assignments match exactly. All completion markers match the extraction report; shard indices are contiguous. A streaming scan found finite 640-D embeddings, `[N,10,256]` signal rows, `[N,320]` packed masks, aligned row counts and window IDs, unique IDs within each dataset, in-range task labels, and no missing task masks encoded as valid labels. UCI HAR sample IDs, labels and split membership also match the CNN input pipeline exactly in train/validation/test.",
        "",
        "Cache metadata records dataset, participant, split, window index/ID, modality, channel order, patch size 32 and preprocessing version `aligned10x256-validmask-v1`.",
        "",
        "## Model and preprocessing differences",
        "",
        "| Pipeline | Input | Normalization and masks |",
        "|---|---|---|",
        "| Original UCI HAR CNN | 100 × 12: accelerometer XYZ, gyroscope XYZ, then six validity channels | Valid samples standardized by per-channel mean/scale fitted on train participants only; invalid values remain zero with validity channels |",
        "| Frozen SLIP cache | 10 × 256 canonical channels: accel XYZ, gyro XYZ, PPG, EDA, temperature, HR; patch size 32 | Resampled/aligned window; each channel divided by its own mean absolute magnitude; invalid inputs use an attention mask |",
        "| Current multitask student | 10 × 256 signal plus the 10 × 256 validity mask, concatenated to 20 Conv1D channels | Uses cached SLIP-aligned values/masks and shared encoder with task-specific heads |",
        "",
        "The original CNN output layer is named `activity_class` and has six UCI HAR classes. UCI mapping is canonical IDs 0–5: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING. The cache uses independent UCI HAR, 18-way PAMAP2, five-way BIDSleep sleep, and masked HR targets; no label-space merging or mapping error was found. WESAD affect labels are not used as clinical event labels.",
        "",
        "Quality handling: SLIP cache stores invalid sensor values separately from packed validity bits; its official processor maps invalid samples to masked patches. The student multiplies signal by validity and concatenates the validity mask. Sleep/HR losses are gated by target masks; unavailable targets are not fabricated as zeros.",
        "",
        "## Existing performance and gap hypotheses",
        "",
        f"The original CNN was re-evaluated using its original participant split and preprocessing. Reproduced validation: accuracy {cnn['splits']['validation']['metrics']['accuracy']:.4f}, macro-F1 {cnn['splits']['validation']['metrics']['macro_f1']:.4f}; test: accuracy {cnn['splits']['test']['metrics']['accuracy']:.4f}, macro-F1 {cnn['splits']['test']['metrics']['macro_f1']:.4f}. This exactly matches the saved reference; test IDs: {cnn['splits']['test']['samples']:,}.",
        "",
        f"Original CNN: {baseline_cnn['model_resources']['parameter_count']:,} parameters. Current multitask student: 139,774 source parameters; 57,214 parameters remain in the INT8 deployed graph. Same-window quantization metrics: UCI HAR FP32/INT8 accuracy {qt_eval['tasks']['uci_har']['fp32']['accuracy']:.4f}/{qt_eval['tasks']['uci_har']['int8']['accuracy']:.4f}; PAMAP2 {qt_eval['tasks']['pamap2']['fp32']['accuracy']:.4f}/{qt_eval['tasks']['pamap2']['int8']['accuracy']:.4f}; sleep {qt_eval['tasks']['sleep']['fp32']['accuracy']:.4f}/{qt_eval['tasks']['sleep']['int8']['accuracy']:.4f}; PPG-DaLiA HR MAE {qt_eval['tasks']['heart_rate']['fp32_mae']:.2f}/{qt_eval['tasks']['heart_rate']['int8_mae']:.2f} bpm.",
        "",
        "Potential causes are not mutually exclusive: a 100-point, globally standardized UCI CNN input is different from the 256-point, per-window magnitude-normalized shared student input; the shared encoder has 20 input channels and learns heterogeneous tasks; and the existing 8-epoch CPU student runs had weak UCI/PAMAP results. No single-task controlled ablation exists, so shared-encoder interference is not established. Frozen SLIP probes also show useful activity information, which argues against a label/cache failure as the sole cause.",
        "",
        "## Detailed evaluation data",
        "",
        "See [`cnn_teacher_evaluation.json`](cnn_teacher_evaluation.json), [`teacher_linear_probe_metrics.json`](teacher_linear_probe_metrics.json), and [`frozen_slip_mlp_pilot_metrics.json`](frozen_slip_mlp_pilot_metrics.json) for full per-class and per-participant metrics, confusion matrices, splits, sample counts, training history and elapsed times.",
    ]
    (OUT / "AUDIT_REPORT.md").write_text("\n".join(audit) + "\n", encoding="utf-8")

    teacher = [
        "# Teacher Evaluation",
        "",
        "## Original UCI HAR CNN",
        "",
        f"The original checkpoint `{cnn['checkpoint']}` (SHA-256 `{cnn['checkpoint_sha256']}`) was evaluated on the recorded seed-42 split with the original adapter, train-fitted normalization, 100 × 12 ordering, and no retraining. Reproduction matches the saved test result exactly: **79.52% accuracy / 0.7957 macro-F1** on 2,075 test windows. Validation was **92.52% / 0.9228 macro-F1** on 1,711 windows. The saved INT8 CNN reached **79.33% / 0.7940** on the same test windows. It has 7,302 parameters; TFLite file size is 18,568 bytes.",
        "",
        "CNN probabilities, `log(p)` soft logits, predictions, confidence, labels, participants and exact sample IDs were cached for train/validation/test in `cnn_teacher_logits/uci_har_{split}_soft_targets.npz`. Since the model ends in softmax, `log(p)` is equivalent to pre-softmax logits up to an additive row constant, which cancels in temperature-scaled softmax/KL. IDs and labels were checked against all UCI cache rows before saving. Train targets are for later distillation; held-out targets were used only for evaluation.",
        "",
        "## Frozen SLIP linear probes",
        "",
        "All probes used existing 640-D embeddings. Feature mean/scale and HR target mean/scale were fitted on train participants only. Linear heads were selected by validation macro-F1 (classification) or MAE (HR); test metrics were computed after selection. Seed 42, CPU only, 2,048-row update batches, AdamW, validation early stopping. No SLIP parameter changed.",
        "",
        "| Task | Train labeled windows | Validation accuracy / macro-F1 or MAE | Test accuracy / macro-F1 or MAE, RMSE, correlation |",
        "|---|---:|---:|---:|",
    ]
    for task, result in linear["tasks"].items():
        if task == "heart_rate":
            val = result["validation_metrics"]; test = result["test_metrics"]
            teacher.append(f"| PPG-DaLiA HR | {result['train_labeled_windows']:,} | MAE {val['mae']:.2f} bpm | MAE {test['mae']:.2f} bpm; RMSE {test['rmse']:.2f}; r={test['correlation']:.3f} |")
        else:
            val = result["validation_metrics"]; test = result["test_metrics"]
            teacher.append(f"| {task} | {result['train_labeled_windows']:,} | {val['accuracy']:.4f} / {val['macro_f1']:.4f} | {test['accuracy']:.4f} / {test['macro_f1']:.4f} |")
    teacher += [
        "",
        "PAMAP2 macro-F1 uses all 18 native classes; six classes have zero support in the locked test partition. Full support/precision/recall per class and per participant is present in JSON. Sleep has all five classes represented. All test windows belong to participants in the pre-existing test manifest.",
        "",
        "## Small frozen-embedding MLP pilots",
        "",
        "A 640→128→output ReLU MLP was trained on cached embeddings only (not on sensor encoder weights). Validation determined checkpoint selection and whether a test evaluation was warranted: threshold was +0.03 macro-F1 for classification, or 0.5 bpm HR MAE reduction. Test was evaluated only for tasks clearing that validation threshold.",
        "",
        "| Task | Validation result | Validation gain vs linear | Test evaluation |",
        "|---|---|---:|---|",
    ]
    for task, result in mlp["tasks"].items():
        if task == "heart_rate":
            val = result["validation_metrics"]
            test = result.get("test_metrics")
            desc = f"MAE {val['mae']:.2f} bpm; r={val['correlation']:.3f}"
            gain = f"{result['validation_gain']:.2f} bpm MAE reduction"
            test_desc = f"MAE {test['mae']:.2f}; RMSE {test['rmse']:.2f}; r={test['correlation']:.3f}" if test else "Skipped by validation gate"
        else:
            val = result["validation_metrics"]
            test = result.get("test_metrics")
            desc = f"accuracy {val['accuracy']:.4f}; macro-F1 {val['macro_f1']:.4f}"
            gain = f"{result['validation_gain']:+.4f} macro-F1"
            test_desc = f"accuracy {test['accuracy']:.4f}; macro-F1 {test['macro_f1']:.4f}" if test else "Skipped by validation gate"
        teacher.append(f"| {task} | {desc} | {gain} | {test_desc} |")
    teacher += [
        "",
        "The UCI MLP test result (65.54% accuracy / 0.6623 macro-F1) remains below the specialist CNN. The HR MLP improved over the linear probe but remains worse than the existing multitask student's HR error. PAMAP2's +0.0003 validation macro-F1 did not clear the gate; BIDSleep macro-F1 declined, so neither was tested with the MLP.",
        "",
        "## Interpretation",
        "",
        "Original SLIP embeddings contain useful activity information (especially on PAMAP2 relative to the current student) but are not uniformly strong: linear BIDSleep and HR results are limited. The UCI CNN is a much stronger UCI-specific teacher. This evidence supports keeping frozen SLIP as a complementary representation teacher and using CNN soft-logit targets only for UCI HAR. It does not yet show that combined student distillation improves over either alone.",
    ]
    (OUT / "TEACHER_EVALUATION.md").write_text("\n".join(teacher) + "\n", encoding="utf-8")

    adaptation = [
        "# SLIP Adaptation Decision",
        "",
        "## Decision",
        "",
        "**Keep the original SLIP checkpoint frozen. Do not adapt its sensor encoder in this phase.** The checkpoint is local and hashed in `static_audit_final.json`; all existing teacher embeddings remain intact. Encoder adaptation would invalidate these embeddings and historically required about 76,374 seconds of extraction for the current cache, so the evidence does not justify paying that cost yet.",
        "",
        "## Cheap adaptation evidence",
        "",
        "The fixed linear-probe baseline gave test accuracy/macro-F1 of 61.93%/0.6206 on UCI HAR and 49.25%/0.3056 on PAMAP2, but BIDSleep was 31.65%/0.2590 and PPG-DaLiA HR MAE/RMSE was 15.19/19.83 bpm. The nonlinear frozen-embedding head improved validation UCI macro-F1 by 0.0610 and HR validation MAE by 1.94 bpm, clearing pre-set gates. On test it reached UCI 65.54%/0.6623 and HR MAE/RMSE 13.02/17.73 bpm. It did not surpass the specialist CNN for UCI or the current multitask HR head.",
        "",
        "PAMAP2's MLP validation macro-F1 gain was only 0.0003 and sleep macro-F1 fell by 0.0288, so their test MLP evaluations were skipped. This is evidence for nonlinear task heads on a frozen representation in selected tasks, not evidence that updating SLIP encoder weights improves representations.",
        "",
        "## Recommendation",
        "",
        "Use original frozen SLIP as a complementary embedding teacher for activity/multitask research, with task-specific weights and masks. Add the original UCI CNN as a separate UCI-only teacher. Do not apply the CNN's logits to PAMAP2, sleep or HR. Defer self-supervised or supervised SLIP encoder adaptation until controlled student validation shows a gap that frozen-teacher/head changes cannot address.",
        "",
        "No new cache was generated; no checkpoint was replaced. Full details and validation/test participant results are in `teacher_linear_probe_metrics.json` and `frozen_slip_mlp_pilot_metrics.json`.",
    ]
    (OUT / "SLIP_ADAPTATION_REPORT.md").write_text("\n".join(adaptation) + "\n", encoding="utf-8")

    q = qt_eval["tasks"]
    student = [
        "# Student Experiments and Decision Gate",
        "",
        "## Existing baseline evidence reused",
        "",
        "No previous student artifact was overwritten. The matched Phase 2 supervised-only and SLIP-distilled runs used the same 139,774-parameter architecture and participant splits, with eight training epochs on CPU. They are recorded as historical A/B baselines, not rerun in this audit.",
        "",
        "| Existing variant | UCI HAR acc / macro-F1 | PAMAP2 acc / macro-F1 | BIDSleep acc / macro-F1 | PPG-DaLiA HR MAE / RMSE | Training time |",
        "|---|---:|---:|---:|---:|---:|",
        "| A supervised-only | 0.2742 / 0.1752 | 0.2070 / 0.0854 | 0.3725 / 0.1089 | 11.35 / 16.41 bpm | 606.8 s |",
        "| B SLIP representation KD | 0.4810 / 0.3969 | 0.1506 / 0.0848 | 0.3770 / 0.1491 | 9.48 / 13.91 bpm | 540.7 s |",
        "",
        "## Current selected multitask checkpoint and INT8 evaluation",
        "",
        "No new student was selected. The existing distilled checkpoint and QAT export remain the selected experimental multitask artifacts. The 139,774-parameter FP32 student has 57,214 parameters in its deployed graph.",
        "",
        "| Task | FP32 accuracy / macro-F1 or MAE/RMSE | INT8 accuracy / macro-F1 or MAE/RMSE |",
        "|---|---:|---:|",
        f"| UCI HAR | {q['uci_har']['fp32']['accuracy']:.4f} / {q['uci_har']['fp32']['macro_f1']:.4f} | {q['uci_har']['int8']['accuracy']:.4f} / {q['uci_har']['int8']['macro_f1']:.4f} |",
        f"| PAMAP2 | {q['pamap2']['fp32']['accuracy']:.4f} / {q['pamap2']['fp32']['macro_f1']:.4f} | {q['pamap2']['int8']['accuracy']:.4f} / {q['pamap2']['int8']['macro_f1']:.4f} |",
        f"| BIDSleep | {q['sleep']['fp32']['accuracy']:.4f} / {q['sleep']['fp32']['macro_f1']:.4f} | {q['sleep']['int8']['accuracy']:.4f} / {q['sleep']['int8']['macro_f1']:.4f} |",
        f"| PPG-DaLiA HR | {q['heart_rate']['fp32_mae']:.2f} / {q['heart_rate']['fp32_rmse']:.2f} bpm | {q['heart_rate']['int8_mae']:.2f} / {q['heart_rate']['int8_rmse']:.2f} bpm |",
        "",
        "The original specialist CNN remains the best UCI model (7,302 parameters; FP32 79.52%/0.7957, INT8 79.33%/0.7940). Frozen SLIP linear probes exceed the multitask student on UCI and PAMAP2 activity, but not BIDSleep accuracy or HR regression. This supports testing improved student objectives, but does not identify shared-encoder interference as the cause.",
        "",
        "## Requested controlled experiments",
        "",
        "| Experiment | Status in this run | Reason / available evidence |",
        "|---|---|---|",
        "| A supervised-only | Existing matched baseline reused; not rerun | Historical 8-epoch CPU result recorded above |",
        "| B SLIP representation KD | Existing matched baseline reused; not rerun | Historical result recorded above; linear probes show complementary task information |",
        "| C CNN soft-logit KD, UCI only | Deferred | Original CNN is a strong teacher and sample-ID-aligned soft logits are cached; full student training requires confirmation after this audit |",
        "| D combined SLIP + CNN KD | Deferred | No evidence yet that combined losses beat either teacher; run only after C and validation-based weighting decisions |",
        "",
        "## Answers and limits",
        "",
        "1. **Is SLIP useful?** Yes, as a complementary frozen representation for activity. It is not uniformly strong across sleep and HR.",
        "2. **Does encoder domain adaptation help?** Not tested; no encoder adaptation was justified by these results. Nonlinear heads on frozen embeddings helped UCI/HR validation but do not establish encoder adaptation benefit.",
        "3. **Is the original CNN useful?** Yes, for UCI HAR only; reproduced 79.52% test accuracy and 0.7957 macro-F1.",
        "4. **Does combined distillation win?** Unknown; C/D were not run.",
        "5. **Which task has multitask interference?** Not causally identified. PAMAP2 accuracy and HR are potential weak points, but no matched single-task ablation exists.",
        "6. **Best student and size?** No new student selected. Retained multitask candidate: 139,774 FP32 source parameters; 57,214 deployed INT8 graph parameters. Best UCI model remains the separate 7,302-parameter CNN.",
        "7–8. **Student FP32/INT8 performance?** Exact same-window metrics are in the table and machine-readable evaluation JSON above.",
        "9. **Additional training cost?** The frozen linear probes took about 71.2 CPU seconds total and MLP pilots about 51.2 seconds through validation; previous matched student A/B runs took 606.8/540.7 seconds. No new student training was performed.",
        "10. **Is improvement worth compute/complexity?** The evidence justifies a controlled CNN-only student pilot next, because the teacher is strong and logits are already cached. Combined distillation and encoder adaptation are not yet justified. No claim of improved final student accuracy is made.",
        "",
        "## Deferred work",
        "",
        "Full C/D student training, loss-weight sweeps, task-specific adapter experiments, and SLIP encoder adaptation were not run. This follows the requested confirmation gate. Existing splits, caches, model checkpoints, INT8 exports and firmware were preserved.",
    ]
    (OUT / "STUDENT_EXPERIMENTS.md").write_text("\n".join(student) + "\n", encoding="utf-8")

    log_path = OUT / "EXPERIMENT_LOG.csv"
    fields = ["run_id", "experiment", "status", "split", "train_windows", "validation_result", "test_result",
              "elapsed_seconds", "peak_rss_bytes", "device", "checkpoint", "notes"]
    rows = [
        [OUT.name,"static artifact/cache audit","completed","all",0,"0 completeness errors","0 semantic errors",static["elapsed_seconds"],"not sampled","CPU metadata/streaming scan","see static_audit_final.json","Checked 399716 rows/3173 shards; no cache regeneration"],
        [OUT.name,"original CNN reproduction + logits","completed","train/validation/test",cnn["training_soft_targets"]["samples"],"val acc 0.9252; macro-F1 0.9228","test acc 0.7952; macro-F1 0.7957",cnn["elapsed_seconds"],cnn["peak_rss_bytes_observed"],"CPU TensorFlow",cnn["checkpoint_sha256"],"Sample IDs/labels aligned to cache; log(p) soft logits saved"],
    ]
    for task, result in linear["tasks"].items():
        val=result["validation_metrics"]; test=result["test_metrics"]
        vr=(f"acc={val['accuracy']:.4f}; macro_f1={val['macro_f1']:.4f}" if task!="heart_rate" else f"MAE={val['mae']:.3f}; RMSE={val['rmse']:.3f}; r={val['correlation']:.3f}")
        tr=(f"acc={test['accuracy']:.4f}; macro_f1={test['macro_f1']:.4f}" if task!="heart_rate" else f"MAE={test['mae']:.3f}; RMSE={test['rmse']:.3f}; r={test['correlation']:.3f}")
        rows.append([OUT.name,f"SLIP linear probe {task}","completed","train/validation/test",result["train_labeled_windows"],vr,tr,result["elapsed_seconds"],result["peak_rss_bytes_observed"],"CPU PyTorch",result["checkpoint"],"Selected on validation; per-class/per-participant metrics in JSON"])
    for task, result in mlp["tasks"].items():
        val=result["validation_metrics"]
        vr=(f"acc={val['accuracy']:.4f}; macro_f1={val['macro_f1']:.4f}; gain={result['validation_gain']:+.4f}" if task!="heart_rate" else f"MAE={val['mae']:.3f}; RMSE={val['rmse']:.3f}; gain={result['validation_gain']:.3f} bpm")
        test=result.get("test_metrics")
        tr=(f"acc={test['accuracy']:.4f}; macro_f1={test['macro_f1']:.4f}" if test and task!="heart_rate" else (f"MAE={test['mae']:.3f}; RMSE={test['rmse']:.3f}" if test else result["test_evaluation"]))
        rows.append([OUT.name,f"Frozen SLIP MLP probe {task}","completed; test gated" if test else "validation only; test skipped","train/validation"+("/test" if test else ""),result["train_labeled_windows"],vr,tr,result["elapsed_seconds_through_validation"],"not sampled","CPU PyTorch",result["checkpoint"],"No SLIP encoder updates; threshold is recorded in JSON"])
    for name, variant in distill["variants"].items():
        tm=variant["test_metrics"]
        rows.append([OUT.name,f"Existing student baseline {name}","reused historical result","train/validation/test","see prior report","prior checkpoint selected by validation","UCI acc={:.4f}; PAMAP acc={:.4f}; sleep acc={:.4f}; HR MAE={:.3f}".format(tm["activity"]["uci_har"]["accuracy"],tm["activity"]["pamap2"]["accuracy"],tm["sleep"]["accuracy"],tm["heart_rate"]["mae_bpm"]),distill["resource_summary"]["student_training_seconds"][name],distill["resource_summary"]["student_training_peak_working_set_bytes"],"CPU","existing checkpoint unchanged","Existing 8-epoch run; no retraining in this audit"])
    rows += [
        [OUT.name,"first linear-probe invocation","failed then fixed","train only",0,"not reached","not evaluated",0,"not sampled","CPU PyTorch","none","Script iterator unpacking bug; no checkpoint or source artifact was changed"],
        [OUT.name,"SLIP encoder adaptation","skipped","none",0,"not applicable","not evaluated",0,"not sampled","none","original SLIP preserved","No evidence yet that updating the 2.28 GB encoder is worth regenerating embeddings"],
        [OUT.name,"new full student experiment C CNN KD","deferred pending confirmation","none",0,"not run","not evaluated",0,"not sampled","none","original CNN logits cached","Strong teacher supports a pilot; do not start full student training before confirmation"],
        [OUT.name,"new full student experiment D combined KD","deferred pending C and confirmation","none",0,"not run","not evaluated",0,"not sampled","none","no checkpoint","Combined teacher benefit is unknown"],
    ]
    ensure_new(log_path)
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer=csv.writer(stream); writer.writerow(fields); writer.writerows(rows)

    readme = [
        "# Run reproduction",
        "",
        "Run ID: `"+OUT.name+"`. Use the existing Windows CPU PyTorch/TensorFlow environment; no installs, data downloads, SLIP reload, encoder runs, or cache extraction are required for probes.",
        "",
        "PowerShell commands from repository root (the scripts refuse to overwrite completed outputs; choose a new run ID to repeat):",
        "",
        "```powershell",
        "$env:TQDM_DISABLE='1'; $env:HF_HUB_DISABLE_PROGRESS_BARS='1'",
        "python phase-a/experiments/"+OUT.name+"/audit_static.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/validate_cache_rows.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/run_original_cnn_eval.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/run_slip_linear_probes.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/run_frozen_slip_mlp_pilots.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/write_reports.py *> run.log; Get-Content run.log -Tail 30",
        "python phase-a/experiments/"+OUT.name+"/bundle_metrics.py *> run.log; Get-Content run.log -Tail 30",
        "```",
        "",
        "Dependencies used: Python standard library, NumPy, psutil, TensorFlow (original CNN), and existing CPU PyTorch (SLIP heads). No scikit-learn install was needed. The SLIP checkpoint was not loaded; its existing local cache was used.",
        "",
        "The CNN evaluator needs local UCI HAR data under `phase-a/datasets/raw/uci_har`; probes need the existing `cache/slip_emb/`. All outputs are stored in this run directory. Test MLP evaluation is gated by validation metrics.",
    ]
    (OUT / "README.md").write_text("\n".join(readme)+"\n",encoding="utf-8")
    print("reports written", len(audit), len(teacher), len(adaptation), len(student), "CSV rows", len(rows))


if __name__ == "__main__":
    main()
