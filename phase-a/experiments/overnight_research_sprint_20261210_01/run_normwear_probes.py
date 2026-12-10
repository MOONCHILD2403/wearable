"""Bounded frozen NormWear vs SLIP probes on exact cached WESAD/PAMAP2 IDs.

Only three real accelerometer axes are used for NormWear. Existing participant
splits and SLIP cache are read-only. Participant feature shards are resumable.
"""
from __future__ import annotations

import hashlib, json, os, sys, time
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import numpy as np
import psutil
import torch
from scipy.signal import resample_poly, detrend
from scipy.ndimage import gaussian_filter1d
from torch import nn

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
PHASE_A = ROOT / "phase-a"
sys.path.insert(0, str(PHASE_A))
sys.path.insert(0, str(RUN))
from preprocessing.dataset_sources import source_path
from preprocessing.pamap2_adapter import Pamap2Adapter, PAMAP2_ACTIVITIES
from preprocessing.wesad_adapter import WesadAdapter
from src.sensor_schema import SensorSchema, DataQuality
from NormWear_source.main_model import NormWearModel

DEVICE = torch.device("cuda:0")
MANIFEST = PHASE_A / "artifacts" / "participant_split_manifests.json"
SLIP_CACHE = ROOT / "cache" / "slip_emb"
OUT = RUN / "cache" / "normwear_features"
REPORT = RUN / "metrics.json"
SEED = 1042
PER_CLASS_PARTICIPANT = 4
EPOCHS = 25
BATCH = 64
COMMIT = "ae87d940d907e1a0d104d313bde968aa8ce23099"
CKPT = RUN / "checkpoints" / "normwear_pretrain_ckpt.pth"
CKPT_SHA = "36d0bca18356ccfc8e8916058bf838f26f1212a646f5780b487ad78581a92561"

def digest_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()

def class_metrics(y, pred, nclass):
    cm = np.zeros((nclass, nclass), dtype=np.int64)
    for a, b in zip(y, pred): cm[int(a), int(b)] += 1
    rows = []
    for i in range(nclass):
        tp = int(cm[i, i]); support = int(cm[i].sum()); guessed = int(cm[:, i].sum())
        p = tp / guessed if guessed else 0.0; r = tp / support if support else 0.0
        f = 2*p*r/(p+r) if p+r else 0.0
        rows.append((p, r, f, support))
    return float(np.mean(y == pred)), float(np.mean([r[2] for r in rows])), rows, cm

def split_map():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["datasets"]

def slip_index(dataset: str, participant: str, split: str):
    base = SLIP_CACHE / dataset / split / participant
    paths = sorted(base.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No SLIP shards for {dataset}/{split}/{participant}")
    rows = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["metadata"].item())
            ids = np.asarray(meta["window_id"], dtype=str)
            emb = f["teacher_embedding"].astype(np.float32, copy=False)
            for i, sample_id in enumerate(ids):
                rows[sample_id] = emb[i].copy()
    return rows

def choose_windows(dataset, participant, adapter):
    if dataset == "wesad":
        windows = adapter.iter_participant_windows(participant, window_sec=2, overlap_sec=1)
        class_ids = {"BASELINE": 0, "STRESS": 1, "AMUSEMENT": 2, "MEDITATION": 3}
    else:
        windows = iter(adapter.load_participant_windows(participant, window_sec=2, overlap_sec=1))
        labels = [PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)]
        class_ids = {name: i for i, name in enumerate(labels)}
    candidates = {}
    for w in windows:
        if w.label not in class_ids:
            continue
        acc = w.get_modality("accelerometer")
        if acc is None or acc.channel_names != ["accel_x", "accel_y", "accel_z"]:
            continue
        x = np.asarray(acc.data, dtype=np.float32)
        mask = np.asarray(acc.quality_mask) == DataQuality.VALID
        if x.shape[1:] != (3,) or not mask.all() or not np.isfinite(x).all():
            continue
        rate = float(w.metadata.get("source_sampling_hz", {}).get("accelerometer", 100 if dataset == "pamap2" else 32))
        candidates.setdefault(class_ids[w.label], []).append((w.window_id, x.copy(), rate, w.label))
    chosen = []
    for label in sorted(candidates):
        rows = candidates[label]
        if len(rows) > PER_CLASS_PARTICIPANT:
            idx = np.linspace(0, len(rows) - 1, PER_CLASS_PARTICIPANT).round().astype(int)
            rows = [rows[i] for i in idx]
        chosen.extend((label, *row) for row in rows)
    return sorted(chosen, key=lambda row: row[1])

def normwear_input(signal, native_rate):
    # Official paper preprocessing: linear detrend + Gaussian sigma=1.3 at 65Hz.
    x = np.asarray(signal, dtype=np.float64)
    if native_rate == 32:
        x = resample_poly(x, 65, 32, axis=0)
    elif native_rate == 100:
        x = resample_poly(x, 13, 20, axis=0)
    elif native_rate != 65:
        raise ValueError(f"Unexpected accelerometer rate {native_rate}")
    x = detrend(x, axis=0, type="linear")
    x = gaussian_filter1d(x, sigma=1.3, axis=0, mode="nearest")
    if x.shape[0] != 130 or not np.isfinite(x).all():
        raise ValueError(f"Invalid preprocessed 2s window: {x.shape}")
    return x.T.astype(np.float32, copy=False)

def feature_shard(dataset, split, participant, adapter, model):
    path = OUT / dataset / split / participant / "features.npz"
    signature = {"dataset": dataset, "split": split, "participant": participant,
                 "patch_size": [9, 5], "preprocessing_version": "accel3_native_resample65_detrend_gaussian1.3_v1",
                 "checkpoint_sha256": CKPT_SHA, "source_commit": COMMIT,
                 "per_class_participant_cap": PER_CLASS_PARTICIPANT}
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if json.loads(f["metadata"].item()).get("signature") == signature:
                return
    chosen = choose_windows(dataset, participant, adapter)
    slip = slip_index(dataset, participant, split)
    keep = [row for row in chosen if row[1] in slip]
    if not keep:
        raise RuntimeError(f"No exact cache ID overlap for {dataset} {participant}")
    xx = np.stack([normwear_input(row[2], row[3]) for row in keep])
    ids = [r[1] for r in keep]
    slip_x = np.stack([slip[sid] for sid in ids])
    if dataset == "pamap2":
        # Check cache task and labels against the adapter mapping for every ID.
        for shard in sorted((SLIP_CACHE / dataset / split / participant).glob("shard_*.npz")):
            with np.load(shard, allow_pickle=False) as f:
                meta = json.loads(f["metadata"].item())
                for sid, task, y in zip(meta["window_id"], f["activity_task"], f["activity"]):
                    if sid in set(ids) and (task != "pamap2" or int(y) != next(r[0] for r in keep if r[1] == sid)):
                        raise RuntimeError(f"PAMAP2 label/cache mismatch: {sid}")
    started = time.perf_counter()
    result = []
    with torch.inference_mode():
        for start in range(0, len(xx), 2):
            # The released wrapper converts tensor input to NumPy before CWT;
            # keep samples on CPU and pass CUDA only for its internal encoder.
            batch = torch.from_numpy(np.ascontiguousarray(xx[start:start+2]))
            emb = model.get_embedding(batch, sampling_rate=65, device=DEVICE)
            # Official output [B,C,P,768]; use CLS patch (0), average real channels.
            pooled = emb[:, :, 0, :].mean(dim=1).float().cpu().numpy()
            if pooled.shape[1] != 768 or not np.isfinite(pooled).all():
                raise RuntimeError("Nonfinite or unexpected NormWear output")
            result.append(pooled)
    nw = np.concatenate(result)
    metadata = {"signature": signature, "window_id": ids, "participant_id": participant,
                "dataset": dataset, "split": split, "labels": [r[0] for r in keep],
                "label_names": [r[4] for r in keep], "channel_order": ["accel_x", "accel_y", "accel_z"],
                "native_sampling_hz": [r[3] for r in keep], "target_sampling_hz": 65,
                "window_samples": 130, "matched_slip_ids_sha256": digest_ids(ids),
                "extract_seconds": time.perf_counter()-started}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, normwear_embedding=nw, slip_embedding=slip_x,
                        label=np.asarray([r[0] for r in keep], np.int64),
                        window_id=np.asarray(ids), metadata=np.asarray(json.dumps(metadata)))
    tmp.replace(path)

def load_split(dataset, split):
    paths = sorted((OUT / dataset / split).glob("*/features.npz"))
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["metadata"].item())
            rows.append((f["normwear_embedding"].copy(), f["slip_embedding"].copy(),
                         f["label"].copy(), np.asarray(meta["window_id"], dtype=str)))
    if not rows: raise RuntimeError(f"No extracted rows for {dataset}/{split}")
    return tuple(np.concatenate([r[i] for r in rows]) for i in range(4))

def train_probe(dataset, teacher, classes):
    probe_started = time.perf_counter()
    data = {s: load_split(dataset, s) for s in ("train", "validation", "test")}
    xtr, _, ytr, ids_tr = data["train"]
    xva, _, yva, ids_va = data["validation"]
    xts, _, yts, ids_ts = data["test"]
    dim = xtr.shape[1] if teacher == "normwear" else 640
    xtr = data["train"][0 if teacher == "normwear" else 1]
    xva = data["validation"][0 if teacher == "normwear" else 1]
    xts = data["test"][0 if teacher == "normwear" else 1]
    mean = xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = xtr.std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-6)
    arrays = [torch.from_numpy(((x-mean)/scale).astype(np.float32)) for x in (xtr,xva,xts)]
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = nn.Linear(dim, len(classes)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.001)
    ckpt_dir = RUN / "probe_checkpoints" / dataset / teacher
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1, best_epoch, patience = -1, 0, 0
    history=[]
    for epoch in range(1, EPOCHS+1):
        model.train(); perm = torch.randperm(len(ytr))
        for ix in perm.split(BATCH):
            xb=arrays[0][ix].to(DEVICE); yb=torch.from_numpy(ytr)[ix].to(DEVICE)
            opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(model(xb),yb)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pred=model(arrays[1].to(DEVICE)).argmax(1).cpu().numpy()
        _, f1, _, _ = class_metrics(yva,pred,len(classes))
        f1=float(f1)
        path=ckpt_dir/f"epoch_{epoch:02d}.pt"
        torch.save({"epoch":epoch,"model":model.state_dict(),"optimizer":opt.state_dict(),"val_macro_f1":f1},path)
        selected=f1>best_f1
        history.append({"epoch":epoch,"validation_macro_f1":f1,"checkpoint":str(path),"selected":selected})
        if selected:
            best_f1=f1;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};patience=0
        else: patience+=1
        if patience>=5: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): pred=model(arrays[2].to(DEVICE)).argmax(1).cpu().numpy()
    acc, macro, rows, cm=class_metrics(yts,pred,len(classes))
    return {"accuracy":acc,"macro_f1":macro,
            "per_class":[{"class":name,"precision":rows[i][0],"recall":rows[i][1],"support":rows[i][3]} for i,name in enumerate(classes)],
            "confusion_matrix":cm.tolist(),"test_ids_sha256":digest_ids(ids_ts.tolist()),"test_sample_count":len(yts),
            "train_validation_test_counts":{"train":len(ytr),"validation":len(yva),"test":len(yts)},"selected_epoch":best_epoch,
            "probe_training_seconds":time.perf_counter()-probe_started,"history":history}

def main():
    if not torch.cuda.is_available(): raise RuntimeError("Use the existing CUDA virtual environment")
    torch.set_num_threads(4)
    schema=SensorSchema.load_from_yaml(PHASE_A/"config"/"sensor_schema.yaml")
    adapters={"wesad":WesadAdapter(source_path("wesad"),schema),
              "pamap2":Pamap2Adapter(source_path("pamap2"),schema)}
    prior = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    splits=split_map(); model=NormWearModel(optimized_cwt=True).to(DEVICE).eval()
    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(state, strict=True)
    torch.cuda.reset_peak_memory_stats(0); started=time.perf_counter(); process=psutil.Process(); rss0=process.memory_info().rss
    for dataset, adapter in adapters.items():
        ds=splits[dataset]["splits"]
        for split, participants in ds.items():
            # manifest key is validation, not val
            for participant in participants:
                feature_shard(dataset,split,participant,adapter,model)
    classes={"wesad":["BASELINE","STRESS","AMUSEMENT","MEDITATION"],
             "pamap2":[PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)]}
    result={"seed":SEED,"probe":"frozen linear probe; train-only standardization; val macro-F1 checkpoint selection","normwear":{"source_commit":COMMIT,"checkpoint_sha256":CKPT_SHA,"checkpoint_loaded_strictly":True,"checkpoint_tensor_count":len(state),"parameter_count":sum(p.numel() for p in model.parameters()),"device":torch.cuda.get_device_name(0)},"datasets":{},
            "extraction_seconds":time.perf_counter()-started,"peak_gpu_allocated_bytes":int(torch.cuda.max_memory_allocated(0)),
            "peak_gpu_reserved_bytes":int(torch.cuda.max_memory_reserved(0)),"process_current_working_set_bytes":int(process.memory_info().rss),
            "process_peak_working_set_bytes":int(getattr(process.memory_info(),"peak_wset",process.memory_info().rss)),"initial_process_rss_bytes":rss0}
    for key in ("first_pass_extraction_seconds", "first_pass_peak_gpu_allocated_bytes",
                "first_pass_peak_gpu_reserved_bytes", "sampled_in_run_max_working_set_bytes"):
        if key in prior:
            result[key] = prior[key]
    for ds in adapters:
        result["datasets"][ds]={"classes":classes[ds],"normwear":train_probe(ds,"normwear",classes[ds]),"slip":train_probe(ds,"slip",classes[ds])}
    REPORT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:{t:{"accuracy":v["accuracy"],"macro_f1":v["macro_f1"],"n":v["test_sample_count"]} for t,v in x.items() if t in ("normwear","slip")} for k,x in result["datasets"].items()},indent=2))

if __name__=="__main__": main()
