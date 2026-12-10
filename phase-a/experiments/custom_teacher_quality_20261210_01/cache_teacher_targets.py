"""Cache improved train/validation teacher semantics and reuse valid hierarchy."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/"phase-a";PREV=PHASE/"experiments"/"custom_teachers_student_20261210_01";sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE/"student"))
from custom_data import shard_paths,load_shard,target_for,hierarchy_target_for
from custom_models import SpecialistTeacher
DEVICE=torch.device("cuda:0");BATCH=128;DATASETS=("uci_har","pamap2","bidsleep","ppg_dalia","wesad");TEACHER_FOR={"uci_har":"activity","pamap2":"activity","bidsleep":"sleep","ppg_dalia":"hr","wesad":"wesad"}
def digest(ids):return hashlib.sha256("\n".join(ids).encode()).hexdigest()
def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
 return h.hexdigest()
def atomic_npz(path,**kw):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**kw);tmp.replace(path)
def main():
 audit=json.loads((RUN/"cache_audit.json").read_text());hr=audit["datasets"]["ppg_dalia"]["train"];mean=float(hr["hr_train_mean_bpm"]);std=float(hr["hr_train_std_bpm"]);wesad_targets={}
 for split in ("train","validation"):
  for p in sorted((RUN/"labels"/"wesad_affect"/split).glob("*/labels.npz")):
   with np.load(p,allow_pickle=False) as z:wesad_targets.update(dict(zip(z["sample_id"].astype(str).tolist(),z["label"].astype(int).tolist())))
 models={};teacher_hashes={}
 for kind in ("activity","sleep","hr","wesad"):
  p=RUN/"teachers"/kind/"checkpoint_selected.pt";ck=torch.load(p,map_location="cpu",weights_only=False);m=SpecialistTeacher(kind,mean,std,architecture=ck["architecture"]).to(DEVICE);m.load_state_dict(ck["model"],strict=True);m.eval();models[kind]=m;teacher_hashes[kind]=sha(p)
 manifest={"splits":["train","validation"],"teacher_checkpoints_sha256":teacher_hashes,"teacher_initialization":"random custom specialist networks","pretrained_sensorlm_used":False,"slip_embedding_used":False,"hierarchy_source_run":str(PREV.relative_to(ROOT)),"datasets":{},"shards":[]}
 for ds in DATASETS:
  kind=TEACHER_FOR[ds];model=models[kind];manifest["datasets"][ds]={}
  for split in ("train","validation"):
   stats={"shards":0,"windows":0,"eligible_targets":0};manifest["datasets"][ds][split]=stats
   for src in shard_paths(ds,split):
    d=load_shard(src);n=len(d["signal"]);logits=[];features=[]
    with torch.inference_mode():
     for begin in range(0,n,BATCH):
      end=min(n,begin+BATCH);s=torch.from_numpy(d["signal"][begin:end]).to(DEVICE);v=torch.from_numpy(d["valid"][begin:end].astype(np.float32)).to(DEVICE);o=model(s,v);features.append(o["feature"].cpu().numpy().astype(np.float16))
      z=o["uci_logits"] if ds=="uci_har" else o["pamap_logits"] if ds=="pamap2" else o["logits"] if ds in ("bidsleep","wesad") else o["hr_norm"]*std+mean;logits.append(z.cpu().numpy().astype(np.float16))
    ids=d["ids"].astype(str);valid=d["valid"].any(axis=(1,2))
    if ds=="uci_har":mask=valid&(d["activity_task"]=="uci_har")&(d["activity"]>=0)
    elif ds=="pamap2":mask=valid&(d["activity_task"]=="pamap2")&(d["activity"]>=0)
    elif ds=="bidsleep":mask=valid&d["sleep_mask"]&(d["sleep"]>=0)
    elif ds=="ppg_dalia":mask=valid&d["heart_rate_mask"]&np.isfinite(d["heart_rate"])
    else:mask=valid&np.asarray([sid in wesad_targets for sid in ids])
    out=target_for(ds,split,src,f"teacher_{kind}");payload={"sample_id":ids,"participant_id":np.asarray([d["participant"]]*n),"split":np.asarray([split]*n),"logits":np.concatenate(logits),"feature":np.concatenate(features),"target_mask":mask.astype(np.uint8),"feature_mask":valid.astype(np.uint8),"quality":d["valid"].mean(axis=-1).astype(np.float16),"teacher_sha256":np.asarray([teacher_hashes[kind]]),"sample_id_sha256":np.asarray([digest(ids)])}
    if out.exists():
     with np.load(out,allow_pickle=False) as old:
      if str(old["teacher_sha256"][0])!=teacher_hashes[kind] or not np.array_equal(old["sample_id"].astype(str),ids):raise RuntimeError(f"target cache mismatch; refusing overwrite: {out}")
    else:atomic_npz(out,**payload)
    hierarchy=hierarchy_target_for(ds,split,src)
    if not hierarchy.exists():raise FileNotFoundError(f"approved hierarchy target missing: {hierarchy}")
    with np.load(hierarchy,allow_pickle=False) as z:
     if not np.array_equal(z["sample_id"].astype(str),ids) or str(z["participant_id"][0])!=str(d["participant"]) or str(z["split"][0])!=split:raise RuntimeError(f"hierarchy target alignment mismatch: {hierarchy}")
     if not np.isfinite(z["stats"]).all() or not np.isfinite(z["structural"]).all() or not np.isfinite(z["quality"]).all():raise RuntimeError(f"hierarchy target quality metadata invalid: {hierarchy}")
     if not np.allclose(z["quality"],d["valid"].mean(axis=-1),atol=1e-6):raise RuntimeError(f"hierarchy validity mask mismatch: {hierarchy}")
    stats["shards"]+=1;stats["windows"]+=n;stats["eligible_targets"]+=int(mask.sum());manifest["shards"].append({"dataset":ds,"participant_id":str(d["participant"]),"split":split,"sample_count":n,"sample_id_sha256":digest(ids),"teacher_target":str(out.relative_to(ROOT)),"teacher_target_sha256":sha(out),"hierarchy_target":str(hierarchy.relative_to(ROOT)),"hierarchy_target_sha256":sha(hierarchy)})
    del d,logits,features
 manifest["hierarchy_scaler_fit_split"]="train_only";manifest["hierarchy_scaler_source_sha256"]=sha(PREV/"hierarchical_scalers.json");(RUN/"hierarchical_scalers.json").write_bytes((PREV/"hierarchical_scalers.json").read_bytes());(RUN/"target_cache_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
 print(json.dumps({"datasets":manifest["datasets"],"shard_records":len(manifest["shards"]),"hierarchy_reused":True,"scaler_fit_split":"train_only","pretrained_sensorlm_used":False},indent=2))
if __name__=="__main__":main()
