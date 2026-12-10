"""One-shot test evaluation after validation selected Student 1 variant B."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np,torch,psutil
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE_A=ROOT/"phase-a"
sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE_A/"student"));sys.path.insert(0,str(PHASE_A))
from train_controlled import (DEVICE,OUT,AUDIT_PATH,CLASS_NAMES,DATASET_FOR_TASK,paths_for,load_shard,evaluate)
from student1_tcn import WearableTCN
from multitask_model import MultitaskWearableStudent
from metrics import classification_metrics

def digest(ids):return hashlib.sha256("\n".join(ids).encode()).hexdigest()
@torch.inference_mode()
def eval_old(model):
    model.eval();acc={"uci_har":{"y":[],"p":[],"ids":[]},"pamap2":{"y":[],"p":[],"ids":[]},"sleep":{"y":[],"p":[],"ids":[]},"heart_rate":{"y":[],"p":[],"ids":[]}}
    paths=sorted(p for task in ("uci_har","pamap2","sleep","heart_rate","representation_only") for p in paths_for(task,"test"))
    for path in paths:
        d=load_shard(path)
        for begin in range(0,len(d["signal"]),128):
            end=min(len(d["signal"]),begin+128);s=d["signal"][begin:end];v=d["valid"][begin:end];good=v.any(axis=(1,2))
            out=model(torch.from_numpy(s).to(DEVICE),torch.from_numpy(v).to(DEVICE));ids=d["window_id"][begin:end]
            tasks=d["activity_task"][begin:end];
            for key,cond,labels,logits in (
                ("uci_har",good&(tasks=="uci_har")&(d["activity"][begin:end]>=0),d["activity"][begin:end],out["activity"]["uci_har"]),
                ("pamap2",good&(tasks=="pamap2")&(d["activity"][begin:end]>=0),d["activity"][begin:end],out["activity"]["pamap2"]),
                ("sleep",good&d["sleep_mask"][begin:end]&(d["sleep"][begin:end]>=0),d["sleep"][begin:end],out["sleep"])):
                if cond.any():
                    a=acc[key];a["y"].extend(labels[cond].tolist());a["p"].extend(logits[torch.from_numpy(cond).to(DEVICE)].argmax(-1).cpu().tolist());a["ids"].extend(ids[cond].tolist())
            cond=good&d["heart_rate_mask"][begin:end]&np.isfinite(d["heart_rate"][begin:end])
            if cond.any():
                a=acc["heart_rate"];a["y"].extend(d["heart_rate"][begin:end][cond].tolist());a["p"].extend(out["heart_rate"][torch.from_numpy(cond).to(DEVICE)].cpu().tolist());a["ids"].extend(ids[cond].tolist())
    report={}
    for task,a in acc.items():
        if not a["y"]:report[task]={"samples":0};continue
        if task=="heart_rate":
            e=np.asarray(a["p"])-np.asarray(a["y"]);report[task]={"samples":len(e),"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e))),"sample_id_sha256":digest(a["ids"])}
        else:
            report[task]=classification_metrics(np.asarray(a["y"]),np.asarray(a["p"]),tuple(CLASS_NAMES[task]));report[task]["samples"]=len(a["y"]);report[task]["sample_id_sha256"]=digest(a["ids"])
    return report

def main():
    start=time.perf_counter();torch.set_num_threads(4);torch.cuda.current_device();torch.cuda.synchronize(0);torch.cuda.reset_peak_memory_stats(0)
    selection=json.loads((RUN/"model_comparison_validation.json").read_text(encoding="utf-8"))
    variant=selection["selected_variant"]
    ckpt_path=OUT/variant/"checkpoint_best.pt"
    ck=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    audit=json.loads(AUDIT_PATH.read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]
    model=WearableTCN(hr_mean=hr["hr_train_mean_bpm"],hr_std=hr["hr_train_std_bpm"]).to(DEVICE)
    model.load_state_dict(ck["model"],strict=True);model.eval()
    new=evaluate(model,"test",float(hr["hr_train_mean_bpm"]),float(hr["hr_train_std_bpm"]))
    old_ckpt=PHASE_A/"student"/"checkpoints"/"slip_multitask_distilled.pt"
    old_saved=torch.load(old_ckpt,map_location="cpu",weights_only=False)
    old=MultitaskWearableStudent({"uci_har":6,"pamap2":18}).to(DEVICE);old.load_state_dict(old_saved["state_dict"],strict=True)
    old_metrics=eval_old(old)
    for task in ("uci_har","pamap2","sleep","heart_rate"):
        if new[task].get("sample_id_sha256")!=old_metrics[task].get("sample_id_sha256"):
            raise RuntimeError(f"selected and old baseline test windows differ for {task}")
    out={"selected_variant":variant,"selected_epoch":ck["epoch"],"selection_source":"validation only; no test metrics used",
         "held_out_split":"locked test participants; BIDSleep restricted to the verified 2-participant test subset",
         "all_invalid_input_windows_excluded":True,"test_metrics":new,"existing_slip_multitask_same_test_windows":old_metrics,
         "existing_slip_student_checkpoint":str(old_ckpt),"existing_checkpoint_training_data_note":"Historical checkpoint trained with the original larger BIDSleep training partition; this comparison is same-window evaluation, not a matched training-data-budget A/B.",
         "elapsed_seconds":time.perf_counter()-start,"peak_gpu_allocated_bytes":int(torch.cuda.max_memory_allocated(0)),
         "peak_gpu_reserved_bytes":int(torch.cuda.max_memory_reserved(0)),"process_working_set_bytes":int(psutil.Process().memory_info().rss)}
    p=RUN/"selected_test_evaluation.json";tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(p)
    brief={}
    for key in ("test_metrics","existing_slip_multitask_same_test_windows"):
        brief[key]={task:{m:val.get(m) for m in ("samples","accuracy","macro_f1","mae","rmse")} for task,val in out[key].items() if isinstance(val,dict)}
    print(json.dumps(brief,indent=2))
if __name__=="__main__":main()
