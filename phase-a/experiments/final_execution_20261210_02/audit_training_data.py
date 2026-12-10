"""Stream train-only task counts/ranges and validate cached UCI CNN targets."""
import json, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
CACHE=ROOT/"cache"/"slip_emb"
CNN=ROOT/"phase-a"/"experiments"/"slip_teacher_audit_20261209_01"/"cnn_teacher_logits"
BIDSLEEP_SUBSET=ROOT/"phase-a"/"experiments"/"bidsleep_reduction_20261210"/"subset_final_validation.json"
subset=json.loads(BIDSLEEP_SUBSET.read_text(encoding="utf-8"))["participants"]
subset_train={p for p,v in subset.items() if v["split"]=="train"}
datasets=("uci_har","pamap2","bidsleep","ppg_dalia","wesad")
summary={"split":"train_only_for_target_statistics","bidsleep_subset_train_participants":sorted(subset_train),"datasets":{},"cnn_logits":{}}
for ds in datasets:
    counts={"windows":0,"activity":0,"sleep":0,"heart_rate":0,"all_invalid_signal_windows":0}
    activity_labels={};sleep_labels={};hr_n=0;hr_sum=0.;hr_sq=0.;mask_counts=np.zeros(10,dtype=np.int64)
    paths=sorted((CACHE/ds/"train").glob("*/shard_*.npz"))
    if ds=="bidsleep":paths=[p for p in paths if p.parent.name in subset_train]
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            n=len(d["signal"]);counts["windows"]+=n
            mask=np.unpackbits(d["valid_mask_packed"],axis=1,count=2560).reshape(n,10,256).astype(bool)
            mask_counts+=mask.sum(axis=(0,2))
            good=mask.any(axis=(1,2))
            counts["all_invalid_signal_windows"]+=int((~good).sum())
            at=d["activity_task"].astype(str); ay=d["activity"]
            am=good&(at==ds)&(ay>=0) if ds in ("uci_har","pamap2") else np.zeros(n,bool)
            counts["activity"]+=int(am.sum())
            for v,c in zip(*np.unique(ay[am],return_counts=True)):activity_labels[str(int(v))]=activity_labels.get(str(int(v)),0)+int(c)
            sm=good&(d["sleep_mask"]>0)&(d["sleep"]>=0) if ds=="bidsleep" else np.zeros(n,bool)
            counts["sleep"]+=int(sm.sum())
            for v,c in zip(*np.unique(d["sleep"][sm],return_counts=True)):sleep_labels[str(int(v))]=sleep_labels.get(str(int(v)),0)+int(c)
            hm=good&(d["heart_rate_mask"]>0)&np.isfinite(d["heart_rate"])
            counts["heart_rate"]+=int(hm.sum())
            if hm.any():
                hr=d["heart_rate"][hm].astype(np.float64);hr_n+=len(hr);hr_sum+=float(hr.sum());hr_sq+=float(np.square(hr).sum())
    counts["activity_label_counts"]=activity_labels;counts["sleep_label_counts"]=sleep_labels
    counts["valid_fraction_by_channel"]=(mask_counts/(max(1,counts["windows"])*256)).round(6).tolist()
    counts["hr_train_mean_bpm"]=hr_sum/hr_n if hr_n else None
    counts["hr_train_std_bpm"]=(max(hr_sq/hr_n-(hr_sum/hr_n)**2,0)**.5) if hr_n else None
    summary["datasets"][ds]=counts

for split in ("train","validation","test"):
    p=CNN/f"uci_har_{split}_soft_targets.npz"
    with np.load(p,allow_pickle=False) as d:
        keys=list(d.files);ids=np.asarray(d["sample_id"],str);y=d["label"].astype(np.int64)
        logits=next(d[k] for k in ("soft_logits","logits","probabilities") if k in d.files)
        summary["cnn_logits"][split]={"keys":keys,"count":len(ids),"shape":list(logits.shape),"finite":bool(np.isfinite(logits).all()),
            "unique_ids":len(set(ids.tolist())),"id_digest_sha256":hashlib.sha256("\n".join(ids.tolist()).encode()).hexdigest(),
            "label_digest_sha256":hashlib.sha256(y.tobytes()).hexdigest()}
train_cache={}
for path in sorted((CACHE/"uci_har"/"train").glob("*/shard_*.npz")):
    with np.load(path,allow_pickle=False) as d:
        meta=json.loads(d["metadata"].item())
        for sid,task,label in zip(meta["window_id"],d["activity_task"].astype(str),d["activity"]):
            if task=="uci_har" and int(label)>=0:train_cache[str(sid)]=(int(label),meta["participant_id"])
with np.load(CNN/"uci_har_train_soft_targets.npz",allow_pickle=False) as d:
    ids=np.asarray(d["sample_id"],str);labels=d["label"];participants=np.asarray(d["participant_id"],str)
    exact=set(ids.tolist())==set(train_cache)
    matches=all(train_cache.get(str(sid))==(int(y),str(p)) for sid,y,p in zip(ids,labels,participants))
    summary["cnn_logits"]["train_cache_alignment"]={"cache_labeled_ids":len(train_cache),"teacher_ids":len(ids),"same_id_set":exact,"all_labels_and_participants_match":matches}
    if not exact or not matches:raise RuntimeError("cached UCI CNN targets do not exactly align with existing UCI train cache")
(Path(__file__).parent/"training_data_audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
