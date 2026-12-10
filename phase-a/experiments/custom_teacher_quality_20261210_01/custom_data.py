"""Lazy participant/shard access for the existing five-dataset cache."""
from __future__ import annotations
import json,sys
from collections import OrderedDict,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];RUN=Path(__file__).resolve().parent;CACHE=ROOT/"cache"/"slip_emb";PHASE=ROOT/"phase-a"
PREVIOUS_RUN=PHASE/"experiments"/"custom_teachers_student_20261210_01"
sys.path.insert(0,str(PHASE/"student"))
from metrics import classification_metrics
MANIFEST=json.loads((PHASE/"artifacts"/"participant_split_manifests.json").read_text(encoding="utf-8"))["datasets"]
SUBSET=json.loads((PHASE/"experiments"/"bidsleep_reduction_20261210"/"subset_final_validation.json").read_text(encoding="utf-8"))["participants"]
DATASET_TASK={"uci_har":"activity_uci","pamap2":"activity_pamap","bidsleep":"sleep","ppg_dalia":"hr","wesad":"wesad"}

def expected_participants(ds,split):
    if ds=="bidsleep":return {p for p,v in SUBSET.items() if v["split"]==split}
    return set(MANIFEST[ds]["splits"][split])

def shard_paths(ds,split):
    paths=sorted((CACHE/ds/split).glob("*/shard_*.npz"));allowed=expected_participants(ds,split)
    if ds=="bidsleep":paths=[p for p in paths if p.parent.name in allowed]
    found={p.parent.name for p in paths}
    if found!=allowed:raise RuntimeError(f"{ds}/{split} participants mismatch: missing={allowed-found}, extra={found-allowed}")
    return paths

def load_shard(path):
    with np.load(path,allow_pickle=False) as z:
        n=len(z["signal"]);meta=json.loads(z["metadata"].item())
        valid=np.unpackbits(z["valid_mask_packed"],axis=1,count=2560).reshape(n,10,256).astype(bool)
        return {"signal":z["signal"].astype(np.float32,copy=False),"valid":valid,
            "activity":z["activity"].astype(np.int64,copy=False),"activity_task":z["activity_task"].astype(str),
            "sleep":z["sleep"].astype(np.int64,copy=False),"sleep_mask":z["sleep_mask"].astype(bool),
            "heart_rate":z["heart_rate"].astype(np.float32,copy=False),"heart_rate_mask":z["heart_rate_mask"].astype(bool),
            "ids":np.asarray(meta["window_id"],dtype=str),"participant":meta["participant_id"],"split":meta["split"]}

class ShardLRU:
    def __init__(self,capacity=16):self.capacity=capacity;self.items=OrderedDict()
    def get(self,path):
        key=str(path)
        if key in self.items:self.items.move_to_end(key);return self.items[key]
        value=load_shard(path);self.items[key]=value
        if len(self.items)>self.capacity:self.items.popitem(last=False)
        return value

def wesad_labels(split):
    out={}
    root=RUN/"labels"/"wesad_affect"/split
    for path in sorted(root.glob("*/labels.npz")):
        with np.load(path,allow_pickle=False) as z:
            for sid,label,mask in zip(z["sample_id"].astype(str),z["label"],z["label_mask"]):
                if mask:out[sid]=int(label)
    return out

def target_for(ds,split,path,kind):
    return RUN/"targets"/kind/split/ds/path.parent.name/(path.stem+".npz")

def hierarchy_target_for(ds,split,path):
    """Reuse the existing train-fitted hierarchy target shard without regeneration."""
    return PREVIOUS_RUN/"targets"/"hierarchy"/split/ds/path.parent.name/(path.stem+".npz")

class TaskIndex:
    """Stores only path/index/label metadata; signal tensors load on demand."""
    def __init__(self,task,split,wlabels=None):
        self.task=task;self.split=split;self.ds={"activity_uci":"uci_har","activity_pamap":"pamap2","sleep":"bidsleep","hr":"ppg_dalia","wesad":"wesad"}[task]
        self.wlabels=wlabels or {};self.rows=defaultdict(list);self.class_counts=defaultdict(int);self.samples=0
        for path in shard_paths(self.ds,split):
            d=load_shard(path);good=d["valid"].any(axis=(1,2))
            if task=="activity_uci":y=d["activity"];ok=good&(d["activity_task"]=="uci_har")&(y>=0)
            elif task=="activity_pamap":y=d["activity"];ok=good&(d["activity_task"]=="pamap2")&(y>=0)
            elif task=="sleep":y=d["sleep"];ok=good&d["sleep_mask"]&(y>=0)
            elif task=="hr":y=d["heart_rate"];ok=good&d["heart_rate_mask"]&np.isfinite(y)
            else:
                y=np.asarray([self.wlabels.get(sid,-1) for sid in d["ids"]],dtype=np.int64);ok=good&(y>=0)
            indices=np.flatnonzero(ok)
            if not len(indices):continue
            self.rows[path.parent.name].append((path,indices,y))
            self.samples+=len(indices)
            if task not in ("hr",):
                vals,cnt=np.unique(y[indices].astype(np.int64),return_counts=True)
                for val,n in zip(vals,cnt):self.class_counts[int(val)]+=int(n)
        self.participants=sorted(self.rows)
        if not self.samples:raise RuntimeError(f"no eligible windows for {task}/{split}")
    def batch(self,batch_size,rng,store):
        picks=[]
        for _ in range(batch_size):
            person=self.participants[int(rng.integers(len(self.participants)))]
            options=self.rows[person];path,indices,y=options[int(rng.integers(len(options)))];idx=int(indices[int(rng.integers(len(indices)))])
            picks.append((path,idx,float(y[idx]) if self.task=="hr" else int(y[idx])))
        signals=[];valids=[];ys=[];ids=[];participants=[]
        for path,idx,y in picks:
            d=store.get(path);signals.append(d["signal"][idx]);valids.append(d["valid"][idx]);ys.append(y);ids.append(d["ids"][idx]);participants.append(d["participant"])
        return {"signal":np.stack(signals),"valid":np.stack(valids),"y":np.asarray(ys,dtype=np.float32 if self.task=="hr" else np.int64),"ids":np.asarray(ids),"participants":np.asarray(participants),"paths":[x[0] for x in picks],"indices":np.asarray([x[1] for x in picks],dtype=np.int64)}

def iter_split_batches(task,split,batch_size,wlabels=None,store=None):
    store=store or ShardLRU(64);ds={"activity_uci":"uci_har","activity_pamap":"pamap2","sleep":"bidsleep","hr":"ppg_dalia","wesad":"wesad"}[task]
    for path in shard_paths(ds,split):
        d=store.get(path);good=d["valid"].any(axis=(1,2))
        if task=="activity_uci":y=d["activity"];ok=good&(d["activity_task"]=="uci_har")&(y>=0)
        elif task=="activity_pamap":y=d["activity"];ok=good&(d["activity_task"]=="pamap2")&(y>=0)
        elif task=="sleep":y=d["sleep"];ok=good&d["sleep_mask"]&(y>=0)
        elif task=="hr":y=d["heart_rate"];ok=good&d["heart_rate_mask"]&np.isfinite(y)
        else:y=np.asarray([wlabels.get(sid,-1) for sid in d["ids"]]);ok=good&(y>=0)
        ix=np.flatnonzero(ok)
        for begin in range(0,len(ix),batch_size):
            rows=ix[begin:begin+batch_size]
            yield {"signal":d["signal"][rows],"valid":d["valid"][rows],"y":y[rows].astype(np.float32 if task=="hr" else np.int64),"ids":d["ids"][rows],"participants":np.asarray([d["participant"]]*len(rows)),"path":path,"indices":rows}
