"""Small nonlinear probes; held-out tests run only after validation selection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import OUT, fit_scaler, fit_target_scaler, shard_paths
from run_slip_linear_probes import BATCH_SIZE, SEED, TASKS, _batches, _evaluate

MAX_EPOCHS = 12
PATIENCE = 3
CLASSIFICATION_VAL_GAIN_THRESHOLD = 0.03
HR_VAL_MAE_GAIN_THRESHOLD = 0.5


def run_task(task, classes, linear_result):
    dataset = {"sleep": "bidsleep", "heart_rate": "ppg_dalia"}.get(task, task)
    train_paths = shard_paths(dataset, "train")
    val_paths = shard_paths(dataset, "validation")
    mean, scale, train_count = fit_scaler(train_paths, task)
    if task == "heart_rate":
        target_mean, target_scale = fit_target_scaler(train_paths, task)
        out_dim = 1
    else:
        target_mean, target_scale = 0.0, 1.0
        out_dim = len(classes)
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(640, 128), nn.ReLU(), nn.Linear(128, out_dim))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    best_value = float("inf") if task == "heart_rate" else -float("inf")
    best_state = None; selected_epoch = 0; wait = 0; history = []
    start = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        model.train(); loss_sum=0.0; seen=0
        for xb,yb in _batches(train_paths, task, mean, scale, target_mean, target_scale,
                              True, SEED + 500 + epoch):
            x=torch.from_numpy(xb); y=torch.from_numpy(yb)
            optimizer.zero_grad(set_to_none=True)
            output=model(x)
            loss=(torch.nn.functional.smooth_l1_loss(output.squeeze(1),y) if task=="heart_rate"
                  else torch.nn.functional.cross_entropy(output,y))
            loss.backward(); optimizer.step(); loss_sum += float(loss.detach())*len(yb); seen += len(yb)
        val=_evaluate(model,val_paths,task,mean,scale,target_mean,target_scale,classes)
        metric=val["metrics"]["mae"] if task=="heart_rate" else val["metrics"]["macro_f1"]
        improved=metric<best_value if task=="heart_rate" else metric>best_value
        if improved:
            best_value=metric;selected_epoch=epoch+1;wait=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(best_state,OUT/f"slip_mlp_probe_{task}_best.pt")
        else: wait+=1
        history.append({"epoch":epoch+1,"train_loss":loss_sum/max(seen,1),"validation":val["metrics"],"selected":improved})
        if wait>=PATIENCE:break
    model.load_state_dict(best_state)
    val=_evaluate(model,val_paths,task,mean,scale,target_mean,target_scale,classes)
    if task=="heart_rate":
        gain=linear_result["validation_metrics"]["mae"]-val["metrics"]["mae"]
        justified=gain>=HR_VAL_MAE_GAIN_THRESHOLD
    else:
        gain=val["metrics"]["macro_f1"]-linear_result["validation_metrics"]["macro_f1"]
        justified=gain>=CLASSIFICATION_VAL_GAIN_THRESHOLD
    result={"task":task,"dataset":dataset,"architecture":"640-128-ReLU-output MLP over frozen embeddings",
            "parameters":sum(p.numel() for p in model.parameters()),"train_labeled_windows":train_count,
            "selected_epoch":selected_epoch,"epochs_run":len(history),"history":history,
            "validation_metrics":val["metrics"],"validation_per_participant":val["per_participant"],
            "linear_validation_metrics":linear_result["validation_metrics"],
            "validation_gain":float(gain),"test_evaluation_justified_by_validation":bool(justified),
            "test_evaluation":"pending" if justified else "skipped: validation gain below prespecified threshold",
            "threshold":HR_VAL_MAE_GAIN_THRESHOLD if task=="heart_rate" else CLASSIFICATION_VAL_GAIN_THRESHOLD,
            "elapsed_seconds_through_validation":time.perf_counter()-start,
            "checkpoint":str((OUT/f"slip_mlp_probe_{task}_best.pt").relative_to(OUT.parents[2]))}
    if justified:
        test_paths=shard_paths(dataset,"test")
        test=_evaluate(model,test_paths,task,mean,scale,target_mean,target_scale,classes)
        result["test_metrics"]=test["metrics"]
        result["test_per_participant"]=test["per_participant"]
        payload={"sample_id":test["sample_id"],"participant_id":test["participant"],
                 "label":test["y"],"prediction":test["pred"]}
        if task!="heart_rate":payload["probabilities"]=test["probabilities"].astype(np.float32)
        np.savez_compressed(OUT/f"slip_mlp_probe_{task}_test_predictions.npz",**payload)
        result["test_evaluation"]="completed_after_validation_selection"
    return result


def main():
    if (OUT/"frozen_slip_mlp_pilot_metrics.json").exists():
        raise FileExistsError("MLP pilot output already exists; use a new run_id to repeat")
    linear=json.loads((OUT/"teacher_linear_probe_metrics.json").read_text(encoding="utf-8"))["tasks"]
    results={}
    for task,classes in TASKS.items():
        results[task]=run_task(task,classes,linear[task])
        (OUT/"frozen_slip_mlp_pilot_metrics.json").write_text(json.dumps({
            "selection":"validation only","test_gate":"classification macro-F1 +0.03 or HR MAE improvement 0.5 bpm",
            "tasks":results},indent=2)+"\n",encoding="utf-8")
        print(task,"val",json.dumps(results[task]["validation_metrics"]),
              "gain",results[task]["validation_gain"],"test_gate",results[task]["test_evaluation_justified_by_validation"])


if __name__=="__main__":main()
