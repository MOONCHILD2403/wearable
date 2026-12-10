"""Train each random-init specialist teacher sequentially; no test split read."""
from __future__ import annotations
import argparse,hashlib,json,os,random,sys,time,threading,subprocess
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,psutil
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/"phase-a";sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE))
from custom_data import TaskIndex,ShardLRU,iter_split_batches,wesad_labels
from quality_data import LocalityTaskIndex
from custom_models import SpecialistTeacher
from preprocessing.pamap2_adapter import PAMAP2_ACTIVITIES
from preprocessing.bidsleep_adapter import BIDSLEEP_LABELS
from preprocessing.wesad_adapter import WESAD_AFFECT_LABELS
from metrics import classification_metrics
DEVICE=torch.device("cuda:0");BATCH=64;STEPS=64;MAX_EPOCHS=40;PATIENCE=8;SEED=20261215
TASKS={"activity":("activity_uci","activity_pamap"),"sleep":("sleep",),"hr":("hr",),"wesad":("wesad",)}
NCLASS={"activity_uci":6,"activity_pamap":18,"sleep":5,"wesad":4}
NAMES={"activity_uci":["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"],"activity_pamap":[PAMAP2_ACTIVITIES[k] for k in sorted(PAMAP2_ACTIVITIES)],"sleep":[BIDSLEEP_LABELS[k] for k in sorted(BIDSLEEP_LABELS)],"wesad":[WESAD_AFFECT_LABELS[k] for k in (1,2,3,4)]}
def atomic_json(p,x):p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(p)
def atomic_torch(p,x):p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp");torch.save(x,tmp);tmp.replace(p)
def class_weights(index,power=0.5):
    n=NCLASS[index.task];counts=np.asarray([index.class_counts.get(i,0) for i in range(n)],np.float64);present=counts>0;w=np.zeros(n,np.float32)
    if present.any():w[present]=(counts.sum()/(present.sum()*counts[present]))**power;w[present]/=w[present].mean()
    return torch.tensor(w,device=DEVICE)
class GpuSampler:
    def __init__(self):self.values=[];self.stop=threading.Event();self.thread=None
    def start(self):
        def run():
            while not self.stop.is_set():
                try:self.values.append(int(subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=2).strip()))
                except Exception:pass
                self.stop.wait(.5)
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
    def close(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=2)
def evaluate(model,task,split,wlabels,hr_mean,hr_std):
    model.eval();ys=[];ps=[];ids=[];store=ShardLRU(64)
    with torch.inference_mode():
      for b in iter_split_batches(task,split,128,wlabels,store):
        s=torch.from_numpy(b["signal"]).to(DEVICE);v=torch.from_numpy(b["valid"].astype(np.float32)).to(DEVICE);o=model(s,v)
        if task=="activity_uci":pred=o["uci_logits"].argmax(-1).cpu().numpy()
        elif task=="activity_pamap":pred=o["pamap_logits"].argmax(-1).cpu().numpy()
        elif task=="sleep" or task=="wesad":pred=o["logits"].argmax(-1).cpu().numpy()
        else:pred=(o["hr_norm"].cpu().numpy()*hr_std+hr_mean)
        ys.extend(b["y"].tolist());ps.extend(pred.tolist());ids.extend(b["ids"].tolist())
    if not ys:return {"samples":0}
    id_hash=hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if task=="hr":
        y=np.asarray(ys);p=np.asarray(ps);e=p-y
        return {"samples":len(y),"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e))),"sample_id_sha256":id_hash}
    result=classification_metrics(np.asarray(ys,np.int64),np.asarray(ps,np.int64),tuple(NAMES[task]));result.update(samples=len(ys),sample_id_sha256=id_hash);return result
def evaluate_all(model,kind,wlabels,hr_mean,hr_std):
    res={t:evaluate(model,t,"validation",wlabels,hr_mean,hr_std) for t in TASKS[kind]}
    vals=[-res["hr"]["mae"]/hr_std if "hr" in res else res[t]["macro_f1"] for t in TASKS[kind]]
    res["selection_score"]=float(np.mean(vals));return res
def train(kind):
    cache_capacity={"activity":64,"sleep":64,"hr":128,"wesad":256}[kind];outdir=RUN/"teachers"/kind;outdir.mkdir(parents=True,exist_ok=True);powers={"activity_uci":.5,"activity_pamap":.75,"sleep":1.0,"wesad":1.0};cfg={"teacher":kind,"tasks":TASKS[kind],"seed":SEED+list(TASKS).index(kind),"batch_size":BATCH,"steps_per_task_per_epoch":STEPS,"max_epochs":MAX_EPOCHS,"patience":PATIENCE,"input_shape":[10,256],"split_policy":"existing participant manifests; BIDSleep 6/2/2 subset","initialization":"random","architecture":{"activity":"UCI HAR baseline-inspired Conv1D 16/32, max-pool, Conv1D 32; other domains dilated TCN; domain dropout"},"class_weight_power":{t:powers[t] for t in TASKS[kind] if t!="hr"},"batch_sampler":f"same participant-uniform policy; within-batch shard grouping; lazy cache capacity {cache_capacity}","scheduler":"ReduceLROnPlateau on validation selection score"}
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest();atomic_json(outdir/"config.json",cfg)
    audit=json.loads((RUN/"cache_audit.json").read_text(encoding="utf-8"));hrmean=float(audit["datasets"]["ppg_dalia"]["train"]["hr_train_mean_bpm"]);hrstd=float(audit["datasets"]["ppg_dalia"]["train"]["hr_train_std_bpm"])
    wtr=wesad_labels("train") if kind=="wesad" else {};wva=wesad_labels("validation") if kind=="wesad" else {}
    indices={t:LocalityTaskIndex(t,"train",wtr) for t in TASKS[kind]};weights={t:class_weights(ix,powers[t]) for t,ix in indices.items() if t!="hr"}
    seed=cfg["seed"];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(4)
    model=SpecialistTeacher(kind,hrmean,hrstd).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=4,min_lr=1e-5)
    last=outdir/"checkpoint_last.pt";best=outdir/"checkpoint_best.pt";metrics_path=outdir/"metrics.json";hist=[];start=0;best_score=-float("inf");best_epoch=0;stale=0
    if metrics_path.exists():hist=json.loads(metrics_path.read_text(encoding="utf-8"))["history"]
    if last.exists():
        ck=torch.load(last,map_location=DEVICE,weights_only=False)
        if ck["config_hash"]!=cfg_hash:raise RuntimeError("teacher resume config changed")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"]);start=int(ck["epoch"]);best_score=float(ck["best_score"]);best_epoch=int(ck["best_epoch"]);stale=int(ck["stale"])
        random.setstate(ck["python_rng"]);np.random.set_state(ck["numpy_rng"]);torch.set_rng_state(ck["torch_rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        if ck.get("complete"):print(f"SKIP complete {kind}");return json.loads(metrics_path.read_text(encoding="utf-8"))
    sampler=GpuSampler();sampler.start()
    for epoch in range(start,MAX_EPOCHS):
        t0=time.perf_counter();sample_begin=len(sampler.values);model.train();tot={t:0. for t in TASKS[kind]};rngs={t:np.random.default_rng(seed+epoch*10007+i*71) for i,t in enumerate(TASKS[kind])};store=ShardLRU(cache_capacity)
        for task,idx in indices.items():
          for _ in range(STEPS):
            b=idx.batch(BATCH,rngs[task],store);s=torch.from_numpy(b["signal"]).pin_memory().to(DEVICE,non_blocking=True);v=torch.from_numpy(b["valid"].astype(np.float32)).pin_memory().to(DEVICE,non_blocking=True);y=torch.from_numpy(b["y"]).pin_memory().to(DEVICE,non_blocking=True)
            if kind=="hr":s=s+torch.randn_like(s)*.01*v
            opt.zero_grad(set_to_none=True);o=model(s,v)
            if task=="activity_uci":loss=F.cross_entropy(o["uci_logits"],y.long(),weight=weights[task])
            elif task=="activity_pamap":loss=F.cross_entropy(o["pamap_logits"],y.long(),weight=weights[task])
            elif task in ("sleep","wesad"):loss=F.cross_entropy(o["logits"],y.long(),weight=weights[task])
            else:loss=F.smooth_l1_loss(o["hr_norm"],(y-hrmean)/hrstd)
            if not torch.isfinite(loss):raise RuntimeError(f"nonfinite {kind}/{task} epoch={epoch+1}")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();tot[task]+=float(loss.detach())
        train_seconds=time.perf_counter()-t0;val=evaluate_all(model,kind,wva,hrmean,hrstd);score=val["selection_score"];sched.step(score)
        if score>best_score+1e-5:
            best_score=score;best_epoch=epoch+1;stale=0;atomic_torch(best,{"teacher":kind,"epoch":best_epoch,"model":model.state_dict(),"validation":val,"config":cfg,"config_hash":cfg_hash})
        else:stale+=1
        util=sampler.values[sample_begin:];epoch_seconds=time.perf_counter()-t0;record={"epoch":epoch+1,"train_loss":{k:tot[k]/STEPS for k in tot},"validation":val,"best_score":best_score,"best_epoch":best_epoch,"seconds":epoch_seconds,"train_seconds":train_seconds,"examples_per_second":int(BATCH*STEPS*len(TASKS[kind])/max(train_seconds,1e-9)),"gpu_utilization_mean_pct":float(np.mean(util)) if util else None,"gpu_utilization_samples":len(util),"peak_gpu_allocated_bytes":int(torch.cuda.max_memory_allocated(DEVICE)),"peak_gpu_reserved_bytes":int(torch.cuda.max_memory_reserved(DEVICE)),"process_rss_bytes":psutil.Process().memory_info().rss}
        hist.append(record);atomic_json(metrics_path,{"config":cfg,"history":hist,"best_epoch":best_epoch,"best_validation_score":best_score})
        state={"teacher":kind,"config_hash":cfg_hash,"epoch":epoch+1,"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"best_score":best_score,"best_epoch":best_epoch,"stale":stale,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),"complete":stale>=PATIENCE or epoch+1==MAX_EPOCHS}
        atomic_torch(last,state);atomic_torch(outdir/f"checkpoint_epoch_{epoch+1:02d}.pt",{"teacher":kind,"epoch":epoch+1,"model":model.state_dict(),"validation":val})
        print(json.dumps({"teacher":kind,"epoch":epoch+1,"train_loss":record["train_loss"],"val_score":score,"best_epoch":best_epoch,"seconds":record["seconds"],"rss":record["process_rss_bytes"],"gpu_peak":record["peak_gpu_allocated_bytes"]}),flush=True)
        if stale>=PATIENCE:break
    sampler.close();ck=torch.load(best,map_location=DEVICE,weights_only=False);model.load_state_dict(ck["model"]);model.eval();final_val=evaluate_all(model,kind,wva,hrmean,hrstd)
    final={"teacher":kind,"selected_epoch":best_epoch,"validation":final_val,"test_evaluated":False,"trained_from_random_init":True,"test_split_opened":False}
    atomic_json(outdir/"selected_validation.json",final)
    if last.exists():
        state=torch.load(last,map_location=DEVICE,weights_only=False);state["complete"]=True;atomic_torch(last,state)
    return final
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--teacher",choices=tuple(TASKS),required=True);args=parser.parse_args();print(json.dumps(train(args.teacher),indent=2),flush=True)
