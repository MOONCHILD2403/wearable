"""Profile cached-batch overhead and small CUDA training steps; no checkpoint writes."""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
PREV=ROOT/'phase-a'/'experiments'/'custom_teachers_student_20261210_01'
sys.path.insert(0,str(PREV));sys.path.insert(0,str(ROOT/'phase-a'/'student'))
from custom_data import TaskIndex,ShardLRU
from custom_models import SharedStudent1
from metrics import classification_metrics
from quality_data import LocalityTaskIndex

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--optimized',action='store_true');args=ap.parse_args()
    dev=torch.device('cuda:0');audit=json.loads((PREV/'cache_audit.json').read_text());hr=audit['datasets']['ppg_dalia']['train']
    index_type=LocalityTaskIndex if args.optimized else TaskIndex;cache_capacity=64 if args.optimized else 16
    if args.optimized:
        before=TaskIndex('activity_uci','train',{});after=LocalityTaskIndex('activity_uci','train',{})
        b1=before.batch(64,np.random.default_rng(991),ShardLRU(16));b2=after.batch(64,np.random.default_rng(991),ShardLRU(64))
        assert np.array_equal(b1['ids'],b2['ids']) and np.array_equal(b1['signal'],b2['signal']) and np.array_equal(b1['y'],b2['y'])
    ck=torch.load(PREV/'students'/'A_supervised'/'checkpoint_best.pt',map_location='cpu',weights_only=False)
    model=SharedStudent1(float(hr['hr_train_mean_bpm']),float(hr['hr_train_std_bpm'])).to(dev);model.load_state_dict(ck['model']);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    samples=[];stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                s=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used','--format=csv,noheader,nounits'],text=True,timeout=2).strip()
                vals=[int(x.strip()) for x in s.split(',')];samples.append(vals)
            except Exception:pass
            stop.wait(.5)
    th=threading.Thread(target=monitor,daemon=True);th.start()
    results=[]
    try:
      for batch_size in (64,128):
        index=index_type('activity_uci','train',{});rng=np.random.default_rng(54001+batch_size);store=ShardLRU(cache_capacity)
        model.train();timing={'batch_cpu_s':0.,'pin_s':0.,'transfer_s':0.,'step_s':0.};steps=32
        for step in range(steps+4):
            t=time.perf_counter();b=index.batch(batch_size,rng,store);timing['batch_cpu_s']+=time.perf_counter()-t
            t=time.perf_counter();xs=torch.from_numpy(b['signal']).pin_memory();vs=torch.from_numpy(b['valid'].astype(np.float32)).pin_memory();ys=torch.from_numpy(b['y']).pin_memory();timing['pin_s']+=time.perf_counter()-t
            t=time.perf_counter();xs=xs.to(dev,non_blocking=True);vs=vs.to(dev,non_blocking=True);ys=ys.to(dev,non_blocking=True);torch.cuda.synchronize();timing['transfer_s']+=time.perf_counter()-t
            t=time.perf_counter();opt.zero_grad(set_to_none=True);o=model(xs,vs);loss=torch.nn.functional.cross_entropy(o['activity_uci'],ys);loss.backward();opt.step();torch.cuda.synchronize();timing['step_s']+=time.perf_counter()-t
            if step==3:timing={k:0. for k in timing}
        elapsed=sum(timing.values());results.append({'batch_size':batch_size,'steps':steps,'examples':steps*batch_size,'timings_s':timing,'total_measured_s':elapsed,'examples_per_s':steps*batch_size/elapsed,'gpu_peak_allocated':torch.cuda.max_memory_allocated(dev),'gpu_peak_reserved':torch.cuda.max_memory_reserved(dev)})
    finally:stop.set();th.join(timeout=2)
    if samples:
        arr=np.asarray(samples);gpu={'samples':len(samples),'mean_utilization_pct':float(arr[:,0].mean()),'p95_utilization_pct':float(np.percentile(arr[:,0],95)),'mean_memory_utilization_pct':float(arr[:,1].mean()),'max_memory_used_mib':int(arr[:,2].max())}
    else:gpu={'samples':0,'error':'nvidia-smi sampling produced no records'}
    out={'device':torch.cuda.get_device_name(0),'batch_profile':results,'gpu_sampler_0_5s':gpu,'process_rss_bytes':__import__('psutil').Process().memory_info().rss,'baseline_preserved':True}
    p=Path(__file__).with_name('gpu_audit_optimized.json' if args.optimized else 'gpu_audit.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
