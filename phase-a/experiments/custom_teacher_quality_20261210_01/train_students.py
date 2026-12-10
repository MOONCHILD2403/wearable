"""Matched supervised-only and custom-teacher-distilled shared Student 1."""
from __future__ import annotations
import argparse,hashlib,json,random,sys,time,threading,subprocess
from collections import OrderedDict
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,psutil
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/"phase-a";sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE/"student"))
from custom_data import TaskIndex,ShardLRU,iter_split_batches,target_for,hierarchy_target_for,wesad_labels
from quality_data import LocalityTaskIndex
from custom_models import SharedStudent1
from train_teachers import NAMES,class_weights,atomic_json,atomic_torch,GpuSampler
from metrics import classification_metrics
DEVICE=torch.device("cuda:0");TASKS=("activity_uci","activity_pamap","sleep","hr","wesad");DS={"activity_uci":"uci_har","activity_pamap":"pamap2","sleep":"bidsleep","hr":"ppg_dalia","wesad":"wesad"}
SEED=20261216;BATCH=128;STEPS=32;MAX_EPOCHS=32;PATIENCE=8

class NpzLRU:
    def __init__(self,capacity=24):self.cap=capacity;self.items=OrderedDict()
    def get(self,path):
        key=str(path)
        if key in self.items:self.items.move_to_end(key);return self.items[key]
        with np.load(path,allow_pickle=False) as z:value={k:z[k] for k in z.files}
        self.items[key]=value
        if len(self.items)>self.cap:self.items.popitem(last=False)
        return value

def fetch_targets(batch,split,kind,cache):
    logs=[];features=[]
    for path,idx,sid in zip(batch["paths"],batch["indices"],batch["ids"]):
        target=cache.get(target_for(DS[batch["task"]],split,path,kind))
        if str(target["sample_id"][idx])!=str(sid):raise RuntimeError(f"teacher target ID mismatch: {sid}")
        logs.append(target["logits"][idx].astype(np.float32));features.append(target["feature"][idx].astype(np.float32))
    return np.stack(logs),np.stack(features)
def fetch_hierarchy(batch,split,cache):
    fields=("stats","stats_mask","structural","structural_mask");got={k:[] for k in fields}
    for path,idx,sid in zip(batch["paths"],batch["indices"],batch["ids"]):
        target=cache.get(hierarchy_target_for(DS[batch["task"]],split,path))
        if str(target["sample_id"][idx])!=str(sid):raise RuntimeError(f"hierarchy target ID mismatch: {sid}")
        for k in fields:got[k].append(target[k][idx])
    return {k:np.stack(v) for k,v in got.items()}
def evaluate(model,split,wlabels,hr_mean,hr_std):
    model.eval();result={};ids_by_task={};store=ShardLRU(256)
    with torch.inference_mode():
      for task in TASKS:
        ys=[];preds=[];ids=[]
        for b in iter_split_batches(task,split,128,wlabels,store):
            s=torch.from_numpy(b["signal"]).to(DEVICE);v=torch.from_numpy(b["valid"].astype(np.float32)).to(DEVICE);o=model(s,v)
            if task=="activity_uci":p=o["activity_uci"].argmax(-1).cpu().numpy()
            elif task=="activity_pamap":p=o["activity_pamap"].argmax(-1).cpu().numpy()
            elif task=="sleep":p=o["sleep"].argmax(-1).cpu().numpy()
            elif task=="wesad":p=o["wesad"].argmax(-1).cpu().numpy()
            else:p=o["hr_bpm"].cpu().numpy()
            ys.extend(b["y"].tolist());preds.extend(p.tolist());ids.extend(b["ids"].tolist())
        ids_by_task[task]=hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if task=="hr":
            y=np.asarray(ys);p=np.asarray(preds);e=p-y;result[task]={"samples":len(y),"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e))),"sample_id_sha256":ids_by_task[task]}
        else:
            m=classification_metrics(np.asarray(ys,np.int64),np.asarray(preds,np.int64),tuple(NAMES[task]));m.update(samples=len(ys),sample_id_sha256=ids_by_task[task]);result[task]=m
    hr_component=1/(1+result["hr"]["mae"]/hr_std)
    result["validation_selection_score"]=float(np.mean([result[t]["macro_f1"] for t in ("activity_uci","activity_pamap","sleep","wesad")]+[hr_component]))
    result["hr_normalized_component"]=hr_component
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--variant",choices=("A_supervised","B_custom_distilled"),required=True);args=ap.parse_args();variant=args.variant
    audit=json.loads((RUN/"cache_audit.json").read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]["train"];hrmean=float(hr["hr_train_mean_bpm"]);hrstd=float(hr["hr_train_std_bpm"])
    scalers=json.loads((RUN/"hierarchical_scalers.json").read_text(encoding="utf-8"));scaler={}
    for key in ("stats","structural"):
      scaler[key]={"mean":torch.tensor(scalers[key]["mean"],device=DEVICE),"scale":torch.tensor(scalers[key]["scale"],device=DEVICE)}
    wtr=wesad_labels("train");wva=wesad_labels("validation");indices={t:LocalityTaskIndex(t,"train",wtr) for t in TASKS};powers={"activity_uci":.5,"activity_pamap":.75,"sleep":1.0,"wesad":1.0};weights={t:class_weights(ix,powers[t]) for t,ix in indices.items() if t!="hr"}
    outdir=RUN/"students"/variant;outdir.mkdir(parents=True,exist_ok=True);config={"variant":variant,"seed":SEED,"batch_size":BATCH,"steps_per_task_per_epoch":STEPS,"max_epochs":MAX_EPOCHS,"patience":PATIENCE,"tasks":TASKS,"student":"one mask-aware shared TCN; 32-D latent; five small task-conditioned affine adapters and dropout; separate dataset heads","split_policy":"locked manifests; BIDSleep 6/2/2 subset","batch_sampler":"participant-uniform with within-batch shard grouping and lazy cache capacity 256","class_weight_power":{"activity_uci":.5,"activity_pamap":.75,"sleep":1.0,"wesad":1.0},"teacher_weights":{"activity_uci":{"logit_kl":.15,"feature_cosine":.05},"activity_pamap":{"logit_kl":.15,"feature_cosine":.05},"sleep":{"logit_kl":.05,"feature_cosine":.05},"hr":{"logit_regression":.05,"feature_cosine":.05},"wesad":{"logit_kl":.15,"feature_cosine":.05},"statistics_masked_mse":.02,"structural_masked_mse":.02},"optimizer":"AdamW lr=8e-4 weight_decay=2e-4","scheduler":"ReduceLROnPlateau on validation selection score","teacher_targets_used":variant=="B_custom_distilled"}
    cfg_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();atomic_json(outdir/"config.json",config)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(4)
    model=SharedStudent1(hrmean,hrstd).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=2e-4);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=4,min_lr=1e-5)
    hist=[];start=0;best=-float("inf");best_epoch=0;stale=0;last=outdir/"checkpoint_last.pt";bestpath=outdir/"checkpoint_best.pt";metrics=outdir/"metrics.json"
    if metrics.exists():hist=json.loads(metrics.read_text(encoding="utf-8"))["history"]
    if last.exists():
        ck=torch.load(last,map_location=DEVICE,weights_only=False)
        if ck["config_hash"]!=cfg_hash:raise RuntimeError("student resume configuration mismatch")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"]);start=ck["epoch"];best=ck["best_score"];best_epoch=ck["best_epoch"];stale=ck["stale"]
        random.setstate(ck["python_rng"]);np.random.set_state(ck["numpy_rng"]);torch.set_rng_state(ck["torch_rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        if ck.get("complete"):print(f"SKIP complete {variant}");return
    teacher_cache=NpzLRU(128);hier_cache=NpzLRU(128);sampler=GpuSampler();sampler.start()
    for epoch in range(start,MAX_EPOCHS):
        t0=time.perf_counter();sample_begin=len(sampler.values);model.train();rngs={t:np.random.default_rng(SEED+epoch*10037+i*53) for i,t in enumerate(TASKS)};store=ShardLRU(256);losses={t:{"supervised":0.,"quality":0.,"logit_kd":0.,"feature_kd":0.,"stats_kd":0.,"structural_kd":0.} for t in TASKS}
        for task in TASKS:
          idx=indices[task]
          for _ in range(STEPS):
            b=idx.batch(BATCH,rngs[task],store);b["task"]=task;s=torch.from_numpy(b["signal"]).pin_memory().to(DEVICE,non_blocking=True);v=torch.from_numpy(b["valid"].astype(np.float32)).pin_memory().to(DEVICE,non_blocking=True);y=torch.from_numpy(b["y"]).pin_memory().to(DEVICE,non_blocking=True);o=model(s,v)
            if task=="activity_uci":sup=F.cross_entropy(o["activity_uci"],y.long(),weight=weights[task])
            elif task=="activity_pamap":sup=F.cross_entropy(o["activity_pamap"],y.long(),weight=weights[task])
            elif task=="sleep":sup=F.cross_entropy(o["sleep"],y.long(),weight=weights[task])
            elif task=="wesad":sup=F.cross_entropy(o["wesad"],y.long(),weight=weights[task])
            else:sup=F.smooth_l1_loss(o["hr_norm"],(y-hrmean)/hrstd)
            qtarget=torch.from_numpy(b["valid"].astype(np.float32).mean(axis=-1)).to(DEVICE);qloss=F.mse_loss(torch.sigmoid(o["quality"]),qtarget)
            kd=feat=stats=struct=torch.zeros((),device=DEVICE)
            if variant=="B_custom_distilled":
                tlog,tfeat=fetch_targets(b,"train",f"teacher_{'activity' if task.startswith('activity_') else 'hr' if task=='hr' else task}",teacher_cache);tl=torch.from_numpy(tlog).to(DEVICE);tftr=torch.from_numpy(tfeat).to(DEVICE)
                smask=torch.ones(len(y),device=DEVICE)
                if task=="hr":
                    teacher_norm=(tl.squeeze(-1)-hrmean)/hrstd;kd=F.smooth_l1_loss(o["hr_norm"],teacher_norm)
                else:
                    student_logits=o["activity_uci"] if task=="activity_uci" else o["activity_pamap"] if task=="activity_pamap" else o[task]
                    temp=2.;kd=F.kl_div(F.log_softmax(student_logits/temp,dim=-1),F.softmax(tl/temp,dim=-1),reduction="batchmean")*(temp*temp)
                feat=(1-F.cosine_similarity(o["feature"],tftr,dim=-1)).mean()
                hp=fetch_hierarchy(b,"train",hier_cache);h={k:torch.from_numpy(vv).to(DEVICE) for k,vv in hp.items()};
                for field in ("stats","structural"):
                    norm=(h[field].float()-scaler[field]["mean"])/scaler[field]["scale"];m=h[field+"_mask"].bool();pred=o[field];err=(pred-norm).square();loss=(err*m).sum()/m.sum().clamp_min(1)
                    if field=="stats":stats=loss
                    else:struct=loss
            total=sup+0.05*qloss
            if variant=="B_custom_distilled":
                kd_weight={"activity_uci":.15,"activity_pamap":.15,"sleep":.05,"hr":.05,"wesad":.15}[task];feat_weight=.05
                total=total+kd_weight*kd+feat_weight*feat+0.02*stats+0.02*struct
            if not torch.isfinite(total):raise RuntimeError(f"nonfinite {variant}/{task} epoch={epoch+1}")
            opt.zero_grad(set_to_none=True);total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            for k,val in (("supervised",sup),("quality",qloss),("logit_kd",kd),("feature_kd",feat),("stats_kd",stats),("structural_kd",struct)):losses[task][k]+=float(val.detach())
        train_seconds=time.perf_counter()-t0;train={t:{k:v/STEPS for k,v in values.items()} for t,values in losses.items()};val=evaluate(model,"validation",wva,hrmean,hrstd);score=val["validation_selection_score"];sched.step(score)
        if score>best+1e-5:
            best=score;best_epoch=epoch+1;stale=0;atomic_torch(bestpath,{"variant":variant,"epoch":best_epoch,"model":model.state_dict(),"validation":val,"config":config,"config_hash":cfg_hash})
        else:stale+=1
        util=sampler.values[sample_begin:];epoch_seconds=time.perf_counter()-t0;record={"epoch":epoch+1,"train_losses":train,"validation":val,"best_validation_score":best,"best_epoch":best_epoch,"seconds":epoch_seconds,"train_seconds":train_seconds,"examples_per_second":int(BATCH*STEPS*len(TASKS)/max(train_seconds,1e-9)),"gpu_utilization_mean_pct":float(np.mean(util)) if util else None,"gpu_utilization_samples":len(util),"peak_gpu_allocated_bytes":int(torch.cuda.max_memory_allocated(DEVICE)),"peak_gpu_reserved_bytes":int(torch.cuda.max_memory_reserved(DEVICE)),"process_rss_bytes":psutil.Process().memory_info().rss}
        hist.append(record);atomic_json(metrics,{"config":config,"history":hist,"best_epoch":best_epoch,"best_validation_score":best});state={"variant":variant,"config_hash":cfg_hash,"epoch":epoch+1,"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"best_score":best,"best_epoch":best_epoch,"stale":stale,"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),"complete":stale>=PATIENCE or epoch+1==MAX_EPOCHS}
        atomic_torch(last,state);atomic_torch(outdir/f"checkpoint_epoch_{epoch+1:02d}.pt",{"variant":variant,"epoch":epoch+1,"model":model.state_dict(),"validation":val})
        print(json.dumps({"variant":variant,"epoch":epoch+1,"train":train,"val_score":score,"best_epoch":best_epoch,"seconds":record["seconds"],"rss":record["process_rss_bytes"],"gpu_peak":record["peak_gpu_allocated_bytes"]}),flush=True)
        if stale>=PATIENCE:break
    sampler.close();ck=torch.load(bestpath,map_location=DEVICE,weights_only=False);state=torch.load(last,map_location=DEVICE,weights_only=False);state["complete"]=True;atomic_torch(last,state)
    atomic_json(outdir/"selected_validation.json",{"variant":variant,"selected_epoch":best_epoch,"validation":ck["validation"],"test_evaluated":False})
    print(f"SELECTED_VALIDATION variant={variant} epoch={best_epoch} score={best}",flush=True)
if __name__=="__main__":main()
