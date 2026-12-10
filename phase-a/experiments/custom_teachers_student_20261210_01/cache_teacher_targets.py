"""Cache selected custom-teacher logits/features and hierarchical targets.

Only train and validation participant shards are consumed here. Test targets
are generated only by the post-selection evaluation script.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/"phase-a";sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE))
from custom_data import shard_paths,load_shard,target_for
from custom_models import SpecialistTeacher
from hierarchical_targets import compute_hierarchy,fit_masked_scaler
from preprocessing.dataset_sources import load_dataset_sources
DEVICE=torch.device("cuda:0");BATCH=128
DATASETS=("uci_har","pamap2","bidsleep","ppg_dalia","wesad")
TEACHER_FOR={"uci_har":"activity","pamap2":"activity","bidsleep":"sleep","ppg_dalia":"hr","wesad":"wesad"}
def digest(ids):return hashlib.sha256("\n".join(ids).encode()).hexdigest()
def atomic_npz(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**kw);tmp.replace(path)
def main():
    audit=json.loads((RUN/"cache_audit.json").read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]["train"];mean=float(hr["hr_train_mean_bpm"]);std=float(hr["hr_train_std_bpm"])
    wesad_targets={}
    for split in ("train","validation"):
      for person in sorted(audit["datasets"]["wesad"][split]["participants"]):
        p=RUN/"labels"/"wesad_affect"/split/person/"labels.npz"
        with np.load(p,allow_pickle=False) as z:wesad_targets.update(dict(zip(z["sample_id"].astype(str).tolist(),z["label"].astype(int).tolist())))
    models={};hashes={}
    for kind in ("activity","sleep","hr","wesad"):
      path=RUN/"teachers"/kind/"checkpoint_best.pt"
      if not path.exists():raise FileNotFoundError(f"selected teacher missing: {path}")
      ck=torch.load(path,map_location="cpu",weights_only=False);m=SpecialistTeacher(kind,mean,std).to(DEVICE);m.load_state_dict(ck["model"],strict=True);m.eval();models[kind]=m;hashes[kind]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={"splits":["train","validation"],"checkpoint_sha256":hashes,"teacher_models":"random-init custom temporal CNN/TCNs","slip_embedding_used":False,"datasets":{}}
    for ds in DATASETS:
      kind=TEACHER_FOR[ds];model=models[kind];manifest["datasets"][ds]={}
      for split in ("train","validation"):
        manifest["datasets"][ds][split]={"shards":0,"windows":0,"eligible_targets":0}
        for src in shard_paths(ds,split):
          d=load_shard(src);n=len(d["signal"]);logits=[];features=[]
          with torch.inference_mode():
            for begin in range(0,n,BATCH):
              end=min(n,begin+BATCH);s=torch.from_numpy(d["signal"][begin:end]).to(DEVICE);v=torch.from_numpy(d["valid"][begin:end].astype(np.float32)).to(DEVICE);o=model(s,v)
              features.append(o["feature"].cpu().numpy().astype(np.float16))
              if ds=="uci_har":z=o["uci_logits"]
              elif ds=="pamap2":z=o["pamap_logits"]
              elif ds in ("bidsleep","wesad"):z=o["logits"]
              else:z=o["hr_norm"]*std+mean
              logits.append(z.cpu().numpy().astype(np.float16))
          ids=d["ids"].astype(str);valid=d["valid"].any(axis=(1,2))
          if ds=="uci_har":label_mask=valid&(d["activity_task"]=="uci_har")&(d["activity"]>=0)
          elif ds=="pamap2":label_mask=valid&(d["activity_task"]=="pamap2")&(d["activity"]>=0)
          elif ds=="bidsleep":label_mask=valid&d["sleep_mask"]&(d["sleep"]>=0)
          elif ds=="ppg_dalia":label_mask=valid&d["heart_rate_mask"]&np.isfinite(d["heart_rate"])
          else:label_mask=valid&np.asarray([sid in wesad_targets for sid in ids])
          out=target_for(ds,split,src,f"teacher_{kind}");payload={"sample_id":ids,"participant_id":np.asarray([d["participant"]]*n),"split":np.asarray([split]*n),"logits":np.concatenate(logits),"feature":np.concatenate(features),"target_mask":label_mask.astype(np.uint8),"feature_mask":valid.astype(np.uint8),"teacher_sha256":np.asarray([hashes[kind]]),"sample_id_sha256":np.asarray([digest(ids)])}
          if out.exists():
            with np.load(out,allow_pickle=False) as old:
              if str(old["teacher_sha256"][0])!=hashes[kind] or not np.array_equal(old["sample_id"].astype(str),ids):raise RuntimeError(f"existing target cache mismatch; refusing overwrite: {out}")
          else:atomic_npz(out,**payload)
          hier=compute_hierarchy(d["signal"],d["valid"]);hout=target_for(ds,split,src,"hierarchy")
          hp={"sample_id":ids,"participant_id":np.asarray([d["participant"]]*n),"split":np.asarray([split]*n),"stats":hier["stats"].astype(np.float16),"stats_mask":hier["stats_mask"].astype(np.uint8),"structural":hier["structural"].astype(np.float16),"structural_mask":hier["structural_mask"].astype(np.uint8),"quality":hier["quality"].astype(np.float16),"sample_id_sha256":np.asarray([digest(ids)])}
          if hout.exists():
            with np.load(hout,allow_pickle=False) as old:
              if not np.array_equal(old["sample_id"].astype(str),ids):raise RuntimeError(f"hierarchy target ID mismatch: {hout}")
          else:atomic_npz(hout,**hp)
          v=manifest["datasets"][ds][split];v["shards"]+=1;v["windows"]+=n;v["eligible_targets"]+=int(label_mask.sum())
          if digest(ids)!=str(payload["sample_id_sha256"][0]):raise RuntimeError("sample ID digest mismatch")
          del d,hier,features,logits
    train_hier=[p for ds in DATASETS for src in shard_paths(ds,"train") if (p:=target_for(ds,"train",src,"hierarchy")).exists()]
    stats=fit_masked_scaler(train_hier,"stats","stats_mask");struct=fit_masked_scaler(train_hier,"structural","structural_mask")
    scaler={"fit_split":"train_only","stats":{"mean":stats["mean"].tolist(),"scale":stats["scale"].tolist(),"count":stats["count"].tolist()},"structural":{"mean":struct["mean"].tolist(),"scale":struct["scale"].tolist(),"count":struct["count"].tolist()}}
    (RUN/"hierarchical_scalers.json").write_text(json.dumps(scaler,indent=2)+"\n",encoding="utf-8")
    (RUN/"target_cache_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"target_manifest":manifest,"hierarchy_scaler_split":"train_only","stats_dim":len(stats["mean"]),"structural_dim":len(struct["mean"]),"teacher_cache_uses_slip_embeddings":False},indent=2))
if __name__=="__main__":main()
