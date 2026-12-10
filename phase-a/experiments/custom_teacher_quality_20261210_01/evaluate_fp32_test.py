"""Evaluate selected teachers and both Student 1 controls on test once."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/"phase-a";sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE/"student"))
from custom_data import iter_split_batches,ShardLRU,wesad_labels,TaskIndex
from custom_models import SpecialistTeacher,SharedStudent1
from train_teachers import NAMES
from metrics import classification_metrics
DEVICE=torch.device("cuda:0");TASKS=("activity_uci","activity_pamap","sleep","hr","wesad")
TEACHER={"activity_uci":"activity","activity_pamap":"activity","sleep":"sleep","hr":"hr","wesad":"wesad"}
def digest(ids):return hashlib.sha256("\n".join(ids).encode()).hexdigest()
def main():
    selection=json.loads((RUN/"student_selection.json").read_text(encoding="utf-8"));
    if selection["selection_source"]!="validation only; held-out test not read":raise RuntimeError("test evaluation requires validation-only selection")
    audit=json.loads((RUN/"cache_audit.json").read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]["train"];mean=float(hr["hr_train_mean_bpm"]);std=float(hr["hr_train_std_bpm"])
    teachers={}
    for kind in ("activity","sleep","hr","wesad"):
        ck=torch.load(RUN/"teachers"/kind/"checkpoint_selected.pt",map_location="cpu",weights_only=False);m=SpecialistTeacher(kind,mean,std,architecture=ck["architecture"]).to(DEVICE);m.load_state_dict(ck["model"],strict=True);m.eval();teachers[kind]=m
    students={}
    for variant in ("A_supervised","B_custom_distilled"):
        ck=torch.load(RUN/"students"/variant/"checkpoint_best.pt",map_location="cpu",weights_only=False);m=SharedStudent1(mean,std).to(DEVICE);m.load_state_dict(ck["model"],strict=True);m.eval();students[variant]=m
    labels_w=wesad_labels("test");labels_train=wesad_labels("train");result={"selection":selection,"split":"held-out test participants","test_labels_read_after_selection":True,"tasks":{}}
    with torch.inference_mode():
      for task in TASKS:
        ys=[];ids=[];preds={"teacher":[],"A_supervised":[],"B_custom_distilled":[]};store=ShardLRU(12);kind=TEACHER[task]
        for b in iter_split_batches(task,"test",128,labels_w,store):
            s=torch.from_numpy(b["signal"]).to(DEVICE);v=torch.from_numpy(b["valid"].astype(np.float32)).to(DEVICE);to=teachers[kind](s,v);outs={k:m(s,v) for k,m in students.items()}
            if task=="activity_uci":p=to["uci_logits"].argmax(-1).cpu().numpy();pa=outs["A_supervised"]["activity_uci"].argmax(-1).cpu().numpy();pb=outs["B_custom_distilled"]["activity_uci"].argmax(-1).cpu().numpy()
            elif task=="activity_pamap":p=to["pamap_logits"].argmax(-1).cpu().numpy();pa=outs["A_supervised"]["activity_pamap"].argmax(-1).cpu().numpy();pb=outs["B_custom_distilled"]["activity_pamap"].argmax(-1).cpu().numpy()
            elif task=="sleep":p=to["logits"].argmax(-1).cpu().numpy();pa=outs["A_supervised"]["sleep"].argmax(-1).cpu().numpy();pb=outs["B_custom_distilled"]["sleep"].argmax(-1).cpu().numpy()
            elif task=="wesad":p=to["logits"].argmax(-1).cpu().numpy();pa=outs["A_supervised"]["wesad"].argmax(-1).cpu().numpy();pb=outs["B_custom_distilled"]["wesad"].argmax(-1).cpu().numpy()
            else:p=to["hr_norm"].cpu().numpy()*std+mean;pa=outs["A_supervised"]["hr_bpm"].cpu().numpy();pb=outs["B_custom_distilled"]["hr_bpm"].cpu().numpy()
            ys.extend(b["y"].tolist());ids.extend(b["ids"].tolist())
            for name,pred in (("teacher",p),("A_supervised",pa),("B_custom_distilled",pb)):preds[name].extend(pred.tolist())
        if not ys:raise RuntimeError(f"no test labels for {task}")
        idhash=digest(ids);out={"samples":len(ys),"sample_id_sha256":idhash,"sample_ids":ids}
        out["sample_ids"]=ids
        for name,pred in preds.items():
            if task=="hr":
                e=np.asarray(pred)-np.asarray(ys);out[name]={"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e)))}
            else:out[name]=classification_metrics(np.asarray(ys,np.int64),np.asarray(pred,np.int64),tuple(NAMES[task]))
        train_index=TaskIndex(task,"train",labels_train)
        if task=="hr":
            baseline=np.full(len(ys),mean,dtype=np.float64);e=baseline-np.asarray(ys);out["majority_or_train_mean_baseline"]={"prediction_bpm":mean,"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e)))}
        else:
            majority=max(train_index.class_counts,key=train_index.class_counts.get);bp=np.full(len(ys),majority,dtype=np.int64);base=classification_metrics(np.asarray(ys,np.int64),bp,tuple(NAMES[task]));out["majority_or_train_mean_baseline"]={"majority_class_id":int(majority),**base}
        out["all_variants_same_sample_ids"]=True;out["student_agreement_A_vs_B"]=float(np.mean(np.asarray(preds["A_supervised"])==np.asarray(preds["B_custom_distilled"])))
        result["tasks"][task]=out
    result["uses_test_for_model_selection"]=False
    path=RUN/"heldout_test_evaluation.json";path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({t:{"samples":x["samples"],"teacher":x["teacher"],"A":x["A_supervised"],"B":x["B_custom_distilled"],"A_B_agreement":x["student_agreement_A_vs_B"]} for t,x in result["tasks"].items()},indent=2))
if __name__=="__main__":main()
