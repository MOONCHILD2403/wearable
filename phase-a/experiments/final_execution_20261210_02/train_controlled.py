"""Resumable, task-balanced Student 1 A/B/C control experiments.

Only existing cached training/validation windows are read. Test data is never
opened by this trainer. Each epoch writes last/epoch/best checkpoints and metrics.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path
os.environ.setdefault("TQDM_DISABLE","1");os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS","1")
import numpy as np
import torch
import torch.nn.functional as F

RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE_A=ROOT/"phase-a"
sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE_A/"student"));sys.path.insert(0,str(PHASE_A))
from student1_tcn import WearableTCN,parameter_count
from metrics import classification_metrics
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES
from preprocessing.bidsleep_adapter import BIDSLEEP_LABELS

CACHE=ROOT/"cache"/"slip_emb";CNN_DIR=ROOT/"phase-a"/"experiments"/"slip_teacher_audit_20261209_01"/"cnn_teacher_logits"
SPLIT_PATH=PHASE_A/"artifacts"/"participant_split_manifests.json"
BIDSLEEP_SUBSET_PATH=PHASE_A/"experiments"/"bidsleep_reduction_20261210"/"subset_final_validation.json"
AUDIT_PATH=RUN/"training_data_audit.json"
OUT=RUN/"training";SEED=20261210;BATCH=64;STEPS=100;MAX_EPOCHS=8
SLIP_WEIGHT=.10;CNN_WEIGHT=.20;CNN_TEMPERATURE=2.0;QUALITY_WEIGHT=.05;STATS_WEIGHT=.02
TASKS=("uci_har","pamap2","sleep","heart_rate","representation_only")
DATASET_FOR_TASK={"uci_har":"uci_har","pamap2":"pamap2","sleep":"bidsleep","heart_rate":"ppg_dalia","representation_only":"wesad"}
CLASS_NAMES={"uci_har":["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"],
             "pamap2":[PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)],
             "sleep":[BIDSLEEP_LABELS[k] for k in range(5)]}
DEVICE=torch.device("cuda:0")

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(path)
def atomic_torch(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp");torch.save(obj,tmp);tmp.replace(path)
def paths_for(task,split):
    ds=DATASET_FOR_TASK[task]
    paths=sorted((CACHE/ds/split).glob("*/shard_*.npz"))
    if ds=="bidsleep":
        subset=json.loads(BIDSLEEP_SUBSET_PATH.read_text(encoding="utf-8"))["participants"]
        allowed={p for p,v in subset.items() if v["split"]==split}
        paths=[p for p in paths if p.parent.name in allowed]
    return paths
def manifest_check(split,task_paths):
    m=json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["datasets"]
    for ds in set(DATASET_FOR_TASK.values()):
        if ds=="bidsleep":
            subset=json.loads(BIDSLEEP_SUBSET_PATH.read_text(encoding="utf-8"))["participants"]
            expected={p for p,v in subset.items() if v["split"]==split}
        else:expected=set(m[ds]["splits"][split])
        found={p.parent.name for task in task_paths if DATASET_FOR_TASK[task]==ds for p in paths_for(task,split)}
        if found!=expected:raise RuntimeError(f"{ds}/{split} cached participants differ from locked manifest: {found ^ expected}")

def cnn_targets():
    path=CNN_DIR/"uci_har_train_soft_targets.npz"
    with np.load(path,allow_pickle=False) as d:
        ids=np.asarray(d["sample_id"],str);y=d["label"].astype(np.int64);logits=d["soft_logits"].astype(np.float32)
        if len(set(ids.tolist()))!=len(ids) or not np.isfinite(logits).all():raise RuntimeError("invalid cached UCI CNN targets")
        return {sid:(logits[i],int(y[i]),str(d["participant_id"][i])) for i,sid in enumerate(ids)}

def load_shard(path):
    with np.load(path,allow_pickle=False) as d:
        n=len(d["signal"]);valid=np.unpackbits(d["valid_mask_packed"],axis=1,count=2560).reshape(n,10,256).astype(np.float32)
        meta=json.loads(d["metadata"].item());ids=np.asarray(meta["window_id"],str)
        return {"signal":d["signal"].astype(np.float32,copy=False),"valid":valid,"teacher":d["teacher_embedding"].astype(np.float32,copy=False),
                "activity":d["activity"].astype(np.int64,copy=False),"activity_task":d["activity_task"].astype(str),
                "sleep":d["sleep"].astype(np.int64,copy=False),"sleep_mask":d["sleep_mask"].astype(bool),
                "heart_rate":d["heart_rate"].astype(np.float32,copy=False),"heart_rate_mask":d["heart_rate_mask"].astype(bool),
                "window_id":ids,"participant":meta["participant_id"]}

def eligible(task,d):
    good=d["valid"].any(axis=(1,2))
    if task=="uci_har":return np.flatnonzero(good&(d["activity_task"]=="uci_har")&(d["activity"]>=0))
    if task=="pamap2":return np.flatnonzero(good&(d["activity_task"]=="pamap2")&(d["activity"]>=0))
    if task=="sleep":return np.flatnonzero(good&d["sleep_mask"]&(d["sleep"]>=0))
    if task=="heart_rate":return np.flatnonzero(good&d["heart_rate_mask"]&np.isfinite(d["heart_rate"]))
    if task=="representation_only":return np.flatnonzero(good&np.isfinite(d["teacher"]).all(axis=1))
    raise ValueError(task)

def row_from(d,i,task,cnn):
    sid=d["window_id"][i];row={"signal":d["signal"][i],"valid":d["valid"][i],"teacher":d["teacher"][i],"task":task,"window_id":sid}
    if task=="uci_har":
        row["y"]=int(d["activity"][i])
        if sid in cnn:
            logits,label,participant=cnn[sid]
            if label!=row["y"] or participant!=d["participant"]:raise RuntimeError(f"UCI CNN target misaligned: {sid}")
            row["cnn_logits"]=logits
    elif task=="pamap2":row["y"]=int(d["activity"][i])
    elif task=="sleep":row["y"]=int(d["sleep"][i])
    elif task=="heart_rate":row["y"]=float(d["heart_rate"][i])
    return row

def task_batches(task,split,steps,seed,cnn):
    rng=np.random.default_rng(seed);paths=paths_for(task,split);rng.shuffle(paths);rows=[];made=0
    for path in paths:
        d=load_shard(path);ix=eligible(task,d)
        if len(ix)==0:continue
        rng.shuffle(ix)
        for i in ix:
            rows.append(row_from(d,int(i),task,cnn))
            if len(rows)==BATCH:
                yield collate(rows);rows=[];made+=1
                if made>=steps:return
    if made<steps:raise RuntimeError(f"Insufficient valid {task}/{split} windows: {made}/{steps} batches")

def collate(rows):
    task=rows[0]["task"]
    batch={"task":task,"signal":np.stack([r["signal"] for r in rows]),"valid":np.stack([r["valid"] for r in rows]),
           "teacher":np.stack([r["teacher"] for r in rows]),"window_id":[r["window_id"] for r in rows]}
    if task!="representation_only":batch["y"]=np.asarray([r["y"] for r in rows],dtype=np.float32 if task=="heart_rate" else np.int64)
    if task=="uci_har" and "cnn_logits" in rows[0]:batch["cnn_logits"]=np.stack([r["cnn_logits"] for r in rows])
    return batch

def make_schedule(split,epoch,cnn):
    gens={t:task_batches(t,split,STEPS,SEED+epoch*1009+sum(map(ord,t)),cnn) for t in TASKS}
    order=list(TASKS);rng=random.Random(SEED+epoch);schedule=[]
    for _ in range(STEPS):
        rng.shuffle(order);schedule.extend(next(gens[t]) for t in order)
    return schedule

def aux_targets(signal,valid):
    count=valid.sum(-1);den=count.clamp_min(1);mean=(signal*valid).sum(-1)/den
    var=(((signal-mean.unsqueeze(-1))**2)*valid).sum(-1)/den
    stats=torch.cat([mean,torch.sqrt(var.clamp_min(0)+1e-8)],dim=1)
    stat_mask=torch.cat([count>0,count>0],dim=1).to(signal.dtype)
    quality=valid.mean(-1)
    return quality,stats,stat_mask

def loss_for(model,out,batch,variant,weights,hr_mean,hr_std):
    task=batch["task"];device=out["latent"].device
    sig=torch.from_numpy(batch["signal"]).to(device);valid=torch.from_numpy(batch["valid"]).to(device)
    qtarget,starget,smask=aux_targets(sig,valid)
    qloss=F.smooth_l1_loss(out["quality"],qtarget)
    serr=F.smooth_l1_loss(out["stats"],starget,reduction="none")
    sloss=(serr*smask).sum()/smask.sum().clamp_min(1)
    supervised=out["latent"].sum()*0
    if task=="uci_har":
        y=torch.as_tensor(batch["y"],device=device,dtype=torch.long);supervised=F.cross_entropy(out["activity_uci_har"],y,weight=weights[task])
    elif task=="pamap2":
        y=torch.as_tensor(batch["y"],device=device,dtype=torch.long);supervised=F.cross_entropy(out["activity_pamap2"],y,weight=weights[task])
    elif task=="sleep":
        y=torch.as_tensor(batch["y"],device=device,dtype=torch.long);supervised=F.cross_entropy(out["sleep"],y,weight=weights[task])
    elif task=="heart_rate":
        y=torch.as_tensor(batch["y"],device=device,dtype=torch.float32);supervised=F.smooth_l1_loss((out["heart_rate"]-hr_mean)/hr_std,(y-hr_mean)/hr_std)
    kd=out["latent"].sum()*0
    if variant in ("B_slip","C_combined"):
        teacher=torch.as_tensor(batch["teacher"],device=device,dtype=torch.float32)
        stud=F.normalize(out["projection"].float(),dim=-1);teacher=F.normalize(teacher,dim=-1)
        cosine=(1-(stud*teacher).sum(-1)).mean()
        if len(stud)>1:
            sd=torch.cdist(stud,stud);td=torch.cdist(teacher,teacher)
            sd=sd/sd.mean().clamp_min(1e-6);td=td/td.mean().clamp_min(1e-6)
            rel=F.smooth_l1_loss(sd,td)
        else:rel=cosine*0
        kd=cosine+rel
    cnn=out["latent"].sum()*0
    if variant=="C_combined" and task=="uci_har":
        teacher_logits=torch.as_tensor(batch["cnn_logits"],device=device,dtype=torch.float32)
        T=CNN_TEMPERATURE
        p=F.softmax(teacher_logits/T,dim=-1)
        cnn=F.kl_div(F.log_softmax(out["activity_uci_har"]/T,dim=-1),p,reduction="batchmean")*(T*T)
    total=supervised+QUALITY_WEIGHT*qloss+STATS_WEIGHT*sloss
    if variant in ("B_slip","C_combined"):total=total+SLIP_WEIGHT*kd
    if variant=="C_combined" and task=="uci_har":total=total+CNN_WEIGHT*cnn
    details={"supervised":float(supervised.detach()),"quality":float(qloss.detach()),"stats":float(sloss.detach()),"slip_kd":float(kd.detach()),"cnn_kd":float(cnn.detach())}
    return total,details

def metrics_class(y,pred,names):
    return classification_metrics(np.asarray(y,dtype=np.int64),np.asarray(pred,dtype=np.int64),tuple(names))

@torch.inference_mode()
def evaluate(model,split,hr_mean,hr_std):
    model.eval();accum={"uci_har":{"y":[],"p":[],"ids":[]},"pamap2":{"y":[],"p":[],"ids":[]},"sleep":{"y":[],"p":[],"ids":[]},"heart_rate":{"y":[],"p":[],"ids":[]}}
    paths=sorted(p for ds in DATASET_FOR_TASK.values() for p in paths_for({"uci_har":"uci_har","pamap2":"pamap2","bidsleep":"sleep","ppg_dalia":"heart_rate","wesad":"representation_only"}[ds],split))
    seen=set()
    for path in paths:
        d=load_shard(path)
        for start in range(0,len(d["signal"]),128):
            end=min(len(d["signal"]),start+128);s=d["signal"][start:end];v=d["valid"][start:end]
            if not v.any(axis=(1,2)).any():continue
            out=model(torch.from_numpy(s).to(DEVICE),torch.from_numpy(v).to(DEVICE));ids=d["window_id"][start:end]
            good=v.any(axis=(1,2))
            for key,condition,label,logits in (
                ("uci_har",(d["activity_task"][start:end]=="uci_har")&(d["activity"][start:end]>=0),d["activity"][start:end],out["activity_uci_har"]),
                ("pamap2",(d["activity_task"][start:end]=="pamap2")&(d["activity"][start:end]>=0),d["activity"][start:end],out["activity_pamap2"]),
                ("sleep",d["sleep_mask"][start:end]&(d["sleep"][start:end]>=0),d["sleep"][start:end],out["sleep"])):
                take=good&condition
                if take.any():
                    a=accum[key];a["y"].extend(label[take].tolist());a["p"].extend(logits[take].argmax(-1).cpu().tolist());a["ids"].extend(ids[take].tolist())
            take=good&d["heart_rate_mask"][start:end]&np.isfinite(d["heart_rate"][start:end])
            if take.any():
                a=accum["heart_rate"];a["y"].extend(d["heart_rate"][start:end][take].tolist());a["p"].extend(out["heart_rate"][torch.from_numpy(take).to(DEVICE)].cpu().tolist());a["ids"].extend(ids[take].tolist())
    result={}
    for task,a in accum.items():
        if not a["y"]:result[task]={"samples":0};continue
        if task=="heart_rate":
            y=np.asarray(a["y"],np.float64);p=np.asarray(a["p"],np.float64);e=p-y
            result[task]={"samples":len(y),"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e))),"normalized_mae_by_train_std":float(np.mean(np.abs(e))/hr_std),"sample_id_sha256":hashlib.sha256("\n".join(a["ids"]).encode()).hexdigest()}
        else:
            result[task]=metrics_class(a["y"],a["p"],CLASS_NAMES[task]);result[task]["samples"]=len(a["y"]);result[task]["sample_id_sha256"]=hashlib.sha256("\n".join(a["ids"]).encode()).hexdigest()
    classes=[result[k]["macro_f1"] for k in ("uci_har","pamap2","sleep") if "macro_f1" in result[k]]
    hr_score=1/(1+result["heart_rate"]["normalized_mae_by_train_std"]) if result["heart_rate"].get("samples",0)>0 else None
    scores=classes+([hr_score] if hr_score is not None else [])
    result["validation_selection_score"]=float(np.mean(scores)) if scores else None
    return result

def class_weights_from_train():
    audit=json.loads(AUDIT_PATH.read_text(encoding="utf-8"));out={}
    for task,key,n in (("uci_har","activity_label_counts",6),("pamap2","activity_label_counts",18),("sleep","sleep_label_counts",5)):
        cnt=audit["datasets"][{"uci_har":"uci_har","pamap2":"pamap2","sleep":"bidsleep"}[task]][key]
        counts=np.asarray([cnt.get(str(i),0) for i in range(n)],np.float64);w=np.zeros(n,np.float32);present=counts>0
        w[present]=np.sqrt(counts[present].sum()/(present.sum()*counts[present]));w[present]/=w[present].mean()
        out[task]=torch.tensor(w,device=DEVICE)
    return out

def initialize_model(audit):
    hr=audit["datasets"]["ppg_dalia"]
    return WearableTCN(hr_mean=hr["hr_train_mean_bpm"],hr_std=hr["hr_train_std_bpm"])

def train_variant(name,seed,steps,epochs,cnn):
    outdir=OUT/name;outdir.mkdir(parents=True,exist_ok=True)
    metrics_path=outdir/"metrics.json";last_path=outdir/"checkpoint_last.pt";best_path=outdir/"checkpoint_best.pt"
    audit=json.loads(AUDIT_PATH.read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"];hr_mean=float(hr["hr_train_mean_bpm"]);hr_std=float(hr["hr_train_std_bpm"])
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.set_num_threads(4)
    model=initialize_model(audit).to(DEVICE);weights=class_weights_from_train()
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    history=[];start_epoch=0;best_score=-1.0;best_epoch=0;best_state=None
    if metrics_path.exists():history=json.loads(metrics_path.read_text(encoding="utf-8")).get("history",[])
    if last_path.exists():
        ck=torch.load(last_path,map_location=DEVICE,weights_only=False)
        if ck["variant"]!=name or ck["config_hash"]!=CONFIG_HASH:raise RuntimeError("resume checkpoint config/variant mismatch")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"])
        start_epoch=int(ck["epoch"]);best_score=float(ck["best_score"]);best_epoch=int(ck["best_epoch"])
        if best_path.exists():best_state=torch.load(best_path,map_location=DEVICE,weights_only=False)["model"]
        if ck.get("early_stopped",False) or start_epoch>=epochs:
            print(f"SKIP complete variant={name}",flush=True)
            return json.loads(metrics_path.read_text(encoding="utf-8"))
    elif metrics_path.exists() and len(history)>=epochs:
        print(f"SKIP complete variant={name}",flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    if best_state is None and best_path.exists():best_state=torch.load(best_path,map_location=DEVICE,weights_only=False)["model"]
    cnn_map=cnn if name=="C_combined" else {}
    for epoch in range(start_epoch,epochs):
        model.train();train_tot={t:{k:0. for k in ("total","supervised","quality","stats","slip_kd","cnn_kd")} for t in TASKS};n_batches={t:0 for t in TASKS}
        # All variants consume identical task-balanced windows and batch order.
        epoch_started=time.perf_counter()
        schedule=make_schedule("train",epoch,cnn_map)
        for batch in schedule:
            task=batch["task"];signal=torch.from_numpy(batch["signal"]).to(DEVICE);valid=torch.from_numpy(batch["valid"]).to(DEVICE)
            opt.zero_grad(set_to_none=True);out=model(signal,valid);loss,detail=loss_for(model,out,batch,name,weights,hr_mean,hr_std)
            if not torch.isfinite(loss):raise RuntimeError(f"nonfinite training loss {name} epoch {epoch+1} task {task}")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            train_tot[task]["total"]+=float(loss.detach())
            for k,v in detail.items():train_tot[task][k]+=v
            n_batches[task]+=1
        scheduler.step();train_report={t:{k:v/max(n_batches[t],1) for k,v in vals.items()} for t,vals in train_tot.items()}
        val=evaluate(model,"validation",hr_mean,hr_std);score=val["validation_selection_score"]
        selected=score is not None and score>best_score
        if selected:
            best_score=score;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            atomic_torch(best_path,{"variant":name,"epoch":best_epoch,"selection_score":best_score,"model":best_state,"config_hash":CONFIG_HASH})
        row={"epoch":epoch+1,"train":train_report,"train_batches_by_task":n_batches,"validation":val,"selected_best":bool(selected),"lr":scheduler.get_last_lr()[0],"duration_seconds":None}
        row["duration_seconds"]=time.perf_counter()-epoch_started
        stop_early=not selected and (epoch+1-best_epoch)>=3
        row["early_stopped_after_epoch"]=bool(stop_early)
        history.append(row)
        checkpoint={"variant":name,"epoch":epoch+1,"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),
                    "best_score":best_score,"best_epoch":best_epoch,"seed":seed,"config_hash":CONFIG_HASH,"early_stopped":stop_early}
        atomic_torch(outdir/f"checkpoint_epoch_{epoch+1:02d}.pt",checkpoint)
        atomic_json(metrics_path,{"variant":name,"seed":seed,"device":torch.cuda.get_device_name(0),"torch":torch.__version__,
            "epochs_completed":epoch+1,"best_epoch":best_epoch,"best_validation_selection_score":best_score,"history":history})
        atomic_torch(last_path,checkpoint)
        print(f"{name} epoch={epoch+1}/{epochs} val_score={score:.4f} uci={val['uci_har'].get('macro_f1',0):.4f} pamap={val['pamap2'].get('macro_f1',0):.4f} sleep={val['sleep'].get('macro_f1',0):.4f} hr_mae={val['heart_rate'].get('mae',float('nan')):.2f} t={row['duration_seconds']:.1f}s",flush=True)
        if stop_early:break
    if best_state is None:raise RuntimeError(f"No validation checkpoint for {name}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))

def smoke_test(model,cnn,weights,hr_mean,hr_std):
    sample=next(task_batches("uci_har","train",1,SEED,cnn));s=torch.from_numpy(sample["signal"]).to(DEVICE);v=torch.from_numpy(sample["valid"]).to(DEVICE)
    model.train();out=model(s,v);loss,_=loss_for(model,out,sample,"C_combined",weights,hr_mean,hr_std);loss.backward()
    finite=bool(torch.isfinite(loss).item()) and all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True);return {"batch":len(s),"loss":float(loss.detach()),"finite_forward_backward":finite}

def make_config(args):
    return {"seed":SEED,"variants":["A_supervised","B_slip","C_combined"],"batch_size":BATCH,"steps_per_task_per_epoch":args.steps,
        "max_epochs":args.epochs,"tasks":list(TASKS),"task_schedule":"equal steps per task; same row order across A/B/C; cap each stream to steps*batch windows per epoch",
        "architecture":"mask-aware residual temporal CNN with dilation rates 1/2/4, 16-dimensional latent","early_stopping_patience_epochs":3,
        "loss_weights":{"quality_aux":QUALITY_WEIGHT,"stats_aux":STATS_WEIGHT,"slip_representation":SLIP_WEIGHT,"uci_cnn_kl":CNN_WEIGHT},
        "cnn_teacher_temperature":CNN_TEMPERATURE,"optimizer":"AdamW(lr=8e-4,weight_decay=1e-4)","scheduler":"CosineAnnealingLR",
        "hr_target_scaler":"train participant PPG-DaLiA only","class_weights":"sqrt inverse-frequency computed from train split only",
        "mask_policy":"loss only on target-valid samples with at least one valid signal value","device":"cuda:0 fp32 (no AMP)",
        "splits_manifest":str(SPLIT_PATH),"bidsleep_subset_manifest":str(BIDSLEEP_SUBSET_PATH),"cache_root":str(CACHE),"test_read_by_trainer":False}

CONFIG_HASH=""
def main():
    global CONFIG_HASH
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=STEPS);parser.add_argument("--epochs",type=int,default=MAX_EPOCHS);parser.add_argument("--variants",nargs="+",default=["A_supervised","B_slip","C_combined"]);args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("CUDA-enabled PyTorch is required")
    cfg=make_config(args);CONFIG_HASH=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(RUN/"training_config.json",{**cfg,"config_hash":CONFIG_HASH})
    taskpaths={t:paths_for(t,"train") for t in TASKS};manifest_check("train",taskpaths);manifest_check("validation",taskpaths)
    cnn=cnn_targets();model=initialize_model(json.loads(AUDIT_PATH.read_text(encoding="utf-8"))).to(DEVICE)
    weights=class_weights_from_train();audit=json.loads(AUDIT_PATH.read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]
    smoke=smoke_test(model,cnn,weights,float(hr["hr_train_mean_bpm"]),float(hr["hr_train_std_bpm"]))
    if not smoke["finite_forward_backward"]:raise RuntimeError("initial CUDA forward/backward check failed")
    atomic_json(RUN/"cuda_smoke.json",smoke)
    results={}
    for name in args.variants:
        if name not in ("A_supervised","B_slip","C_combined"):raise ValueError(name)
        results[name]=train_variant(name,SEED,args.steps,args.epochs,cnn)
    summaries={name:{"best_epoch":v["best_epoch"],"best_validation_selection_score":v["best_validation_selection_score"],
                     "validation":v["history"][v["best_epoch"]-1]["validation"]} for name,v in results.items() if v.get("history")}
    selected=max(summaries,key=lambda k:summaries[k]["best_validation_selection_score"])
    atomic_json(RUN/"model_comparison_validation.json",{"selection":"highest mean validation score: macro-F1 of UCI/PAMAP2/sleep plus 1/(1+HR MAE/train-HR-std); test untouched",
        "variants":summaries,"selected_variant":selected,"selected_checkpoint":str(OUT/selected/"checkpoint_best.pt")})
    print(f"SELECTED_BY_VALIDATION={selected} score={summaries[selected]['best_validation_selection_score']:.5f}",flush=True)

if __name__=="__main__":
    epoch_started=time.perf_counter()
    main()
