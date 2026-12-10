"""Extract WESAD's dataset-defined affect IDs one participant at a time.

Only train/validation are processed by default. Test is opt-in for final
evaluation after checkpoint selection.
"""
import argparse,hashlib,json,sys,time,threading
from pathlib import Path
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parents[3];RUN=Path(__file__).resolve().parent;PHASE=ROOT/"phase-a"
sys.path.insert(0,str(PHASE))
from preprocessing.wesad_adapter import WesadAdapter,WESAD_AFFECT_LABELS
from preprocessing.dataset_sources import load_dataset_sources
from src.sensor_schema import SensorSchema
MAN=json.loads((PHASE/"artifacts"/"participant_split_manifests.json").read_text(encoding="utf-8"))["datasets"]["wesad"]["splits"]
CLASS_IDS=(1,2,3,4);CLASS_NAMES=[WESAD_AFFECT_LABELS[i] for i in CLASS_IDS]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--split",choices=("train","validation","test","train-validation"),default="train-validation");args=ap.parse_args()
    splits=("train","validation") if args.split=="train-validation" else (args.split,)
    root=Path(load_dataset_sources()["wesad"]["root"]);schema=SensorSchema.load_from_yaml(PHASE/"config"/"sensor_schema.yaml");adapter=WesadAdapter(root,schema)
    available=set(adapter.list_participants());report={"source_root":str(adapter.dataset_root),"window_seconds":2.0,"overlap_seconds":1.0,"class_names":CLASS_NAMES,"splits":{}}
    proc=psutil.Process();peak=[proc.memory_info().rss];stop=threading.Event()
    def monitor():
        while not stop.wait(.2):peak[0]=max(peak[0],proc.memory_info().rss)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
      for split in splits:
        participants=sorted(MAN[split]);missing=set(participants)-available
        if missing:raise RuntimeError(f"WESAD raw participants absent for {split}: {sorted(missing)}")
        report["splits"][split]={}
        for person in participants:
          start=time.perf_counter();ids=[];original=[];labels=[]
          for window in adapter.iter_participant_windows(person,window_sec=2.,overlap_sec=1.,use_wrist_only=True,include_ecg_hr_target=False):
            affect=window.metadata.get("affect_id")
            if affect not in CLASS_IDS:continue
            ids.append(window.window_id);original.append(int(affect));labels.append(CLASS_IDS.index(int(affect)))
          if len(ids)!=len(set(ids)):raise RuntimeError(f"duplicate WESAD window IDs for {person}")
          path=RUN/"labels"/"wesad_affect"/split/person;path.mkdir(parents=True,exist_ok=True)
          digest=hashlib.sha256("\n".join(ids).encode()).hexdigest()
          np.savez_compressed(path/"labels.npz",sample_id=np.asarray(ids,dtype="U64"),participant_id=np.asarray([person]*len(ids),dtype="U16"),
              split=np.asarray([split]*len(ids),dtype="U12"),label=np.asarray(labels,dtype=np.int64),original_affect_id=np.asarray(original,dtype=np.int8),label_mask=np.ones(len(ids),dtype=np.uint8))
          report["splits"][split][person]={"labeled_windows":len(ids),"class_counts":{name:int(np.sum(np.asarray(labels)==i)) for i,name in enumerate(CLASS_NAMES)},"sample_id_sha256":digest,"seconds":time.perf_counter()-start,"peak_process_rss_bytes":peak[0]}
          print(f"{split} {person} labels={len(ids)} time_s={report['splits'][split][person]['seconds']:.1f} peak_rss={peak[0]}",flush=True)
    finally:stop.set();thread.join(timeout=2)
    # Verify every extracted label target maps to the pre-existing cache window ID.
    for split in splits:
      for person in sorted(MAN[split]):
        side=RUN/"labels"/"wesad_affect"/split/person/"labels.npz"
        with np.load(side,allow_pickle=False) as z:label_ids=set(z["sample_id"].astype(str).tolist())
        found=set()
        for shard in sorted((ROOT/"cache"/"slip_emb"/"wesad"/split/person).glob("shard_*.npz")):
          with np.load(shard,allow_pickle=False) as z:found.update(json.loads(z["metadata"].item())["window_id"])
        missing=label_ids-found
        if missing:raise RuntimeError(f"WESAD adapter labels not aligned to cached IDs for {split}/{person}: {len(missing)}")
        report["splits"][split][person]["cache_id_alignment"]={"labeled_ids":len(label_ids),"matched_ids":len(label_ids),"sha256":hashlib.sha256("\n".join(sorted(label_ids)).encode()).hexdigest()}
    report["peak_process_rss_bytes"]=peak[0];report["test_labels_processed"]=bool("test" in splits)
    out=RUN/"wesad_label_alignment.json";out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"splits":{s:{p:x["labeled_windows"] for p,x in vals.items()} for s,vals in report["splits"].items()},"peak_rss_bytes":peak[0],"test_labels_processed":report["test_labels_processed"]},indent=2))
if __name__=="__main__":main()
