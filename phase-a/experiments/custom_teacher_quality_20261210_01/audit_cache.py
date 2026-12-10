"""Streaming schema/split/label audit for custom-teacher inputs."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];RUN=Path(__file__).resolve().parent;CACHE=ROOT/"cache"/"slip_emb";PHASE=ROOT/"phase-a"
SPLITS=json.loads((PHASE/"artifacts"/"participant_split_manifests.json").read_text(encoding="utf-8"))["datasets"]
SUBSET=json.loads((PHASE/"experiments"/"bidsleep_reduction_20261210"/"subset_final_validation.json").read_text(encoding="utf-8"))["participants"]
DATASETS=("uci_har","pamap2","bidsleep","ppg_dalia","wesad")
def expected(ds,split):
    if ds=="bidsleep":return {p for p,v in SUBSET.items() if v["split"]==split}
    return set(SPLITS[ds]["splits"][split])
def main():
    out={"cache_root":str(CACHE),"bidsleep_subset":{"participants":SUBSET,"splits":{s:sorted(expected("bidsleep",s)) for s in ("train","validation","test")}},"datasets":{}}
    for ds in DATASETS:
        out["datasets"][ds]={}
        for split in ("train","validation","test"):
            paths=sorted((CACHE/ds/split).glob("*/shard_*.npz"));want=expected(ds,split)
            if ds=="bidsleep":paths=[p for p in paths if p.parent.name in want]
            participants={p.parent.name for p in paths}
            if participants!=want:raise RuntimeError(f"{ds}/{split} participant mismatch: missing={want-participants}, extra={participants-want}")
            row={"participants":sorted(participants),"shards":len(paths),"windows":0}
            if split!="test":
                row.update({"valid_windows":0,"label_counts":{},"valid_hr_count":0,"invalid_hr_count":0})
                hr_n=0;hr_sum=0.;hr_sq=0.
                for path in paths:
                    with np.load(path,allow_pickle=False) as d:
                        n=len(d["signal"]);row["windows"]+=n
                        valid=np.unpackbits(d["valid_mask_packed"],axis=1,count=2560).reshape(n,10,256).astype(bool)
                        row["valid_windows"]+=int(valid.any(axis=(1,2)).sum())
                        if ds in ("uci_har","pamap2"):
                            y=d["activity"].astype(np.int64);task=d["activity_task"].astype(str);select=(y>=0)&(task==ds)
                            vals,cnt=np.unique(y[select],return_counts=True)
                            for k,v in zip(vals,cnt):row["label_counts"][str(int(k))]=row["label_counts"].get(str(int(k)),0)+int(v)
                        if ds=="bidsleep":
                            y=d["sleep"].astype(np.int64);mask=d["sleep_mask"].astype(bool)&(y>=0)
                            vals,cnt=np.unique(y[mask],return_counts=True)
                            for k,v in zip(vals,cnt):row["label_counts"][str(int(k))]=row["label_counts"].get(str(int(k)),0)+int(v)
                        if ds=="ppg_dalia":
                            mask=d["heart_rate_mask"].astype(bool)&np.isfinite(d["heart_rate"]);x=d["heart_rate"][mask].astype(np.float64)
                            row["valid_hr_count"]+=int(mask.sum());row["invalid_hr_count"]+=int((~mask).sum());hr_n+=len(x);hr_sum+=float(x.sum());hr_sq+=float(np.square(x).sum())
                if ds=="ppg_dalia" and hr_n:
                    mean=hr_sum/hr_n;row["hr_train_mean_bpm"]=mean;row["hr_train_std_bpm"]=float(max(0.,hr_sq/hr_n-mean*mean)**.5)
                if ds=="wesad":row["affect_label_source"]="not stored in cache; attach from existing adapter by exact window_id; WESAD-derived HR supervision excluded"
            else:
                row["windows"]=-1
                row["note"]="test shard contents intentionally unopened before checkpoint selection"
            out["datasets"][ds][split]=row
    p=RUN/"cache_audit.json";p.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({d:{s:{"participants":len(x["participants"]),"shards":x["shards"],"windows":x["windows"],"valid_windows":x.get("valid_windows"),"labels":x.get("label_counts")} for s,x in z.items()} for d,z in out["datasets"].items()},indent=2))
if __name__=="__main__":main()
