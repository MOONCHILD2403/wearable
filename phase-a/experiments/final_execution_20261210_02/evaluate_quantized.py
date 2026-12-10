"""Held-out parity and task metrics for selected FP32 versus full INT8 TFLite."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import tensorflow as tf

RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE_A=ROOT/"phase-a"
sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE_A/"student"));sys.path.insert(0,str(PHASE_A))
from train_controlled import paths_for,load_shard,eligible,CLASS_NAMES
from student1_tcn import WearableTCN
from metrics import classification_metrics

TASKS=("uci_har","pamap2","sleep","heart_rate")
OUTPUTS=("activity_uci_har","activity_pamap2","sleep","heart_rate","latent","quality")

def digest(ids):return hashlib.sha256("\n".join(ids).encode()).hexdigest()
def dequant(x,d):
    q=d["quantization_parameters"];return (x.astype(np.float32)-q["zero_points"][0])*q["scales"][0]

def main():
    torch.set_num_threads(4)
    ck=torch.load(RUN/"training"/"B_slip"/"checkpoint_best.pt",map_location="cpu",weights_only=False)
    audit=json.loads((RUN/"training_data_audit.json").read_text(encoding="utf-8"));hr=audit["datasets"]["ppg_dalia"]
    device=torch.device("cpu")
    model=WearableTCN(hr_mean=hr["hr_train_mean_bpm"],hr_std=hr["hr_train_std_bpm"]).to(device)
    model.load_state_dict(ck["model"],strict=True);model.eval()
    it=tf.lite.Interpreter(model_path=str(RUN/"model_int8.tflite"),num_threads=2);it.allocate_tensors()
    ins=it.get_input_details();outs=it.get_output_details()
    out_by_shape={int(d["shape"][-1]):d for d in outs}
    name_by_width={6:"activity_uci_har",18:"activity_pamap2",5:"sleep",1:"heart_rate",16:"latent",10:"quality"}
    if len(ins)!=2 or any(np.dtype(d["dtype"])!=np.int8 for d in ins+outs):raise RuntimeError("TFLite tensor contract is not full int8")
    rows={t:{"y":[],"fp":[],"q":[],"ids":[]} for t in TASKS};errors={n:[] for n in OUTPUTS}
    with torch.inference_mode():
      for task in TASKS:
        width={"uci_har":6,"pamap2":18,"sleep":5,"heart_rate":1}[task]
        selected=out_by_shape[width];selected_name=selected["name"]
        for path in paths_for(task,"test"):
          d=load_shard(path);ix=eligible(task,d)
          for i in ix:
            signal=d["signal"][i:i+1].astype(np.float32);valid=d["valid"][i:i+1].astype(np.float32)
            fp=model(torch.from_numpy(signal).to(device),torch.from_numpy(valid).to(device))
            for inp in ins:
              src=valid if "valid" in inp["name"].lower() else signal
              qp=inp["quantization_parameters"];sc=float(qp["scales"][0]);zp=int(qp["zero_points"][0])
              q=np.clip(np.rint(src/sc+zp),-128,127).astype(np.int8)
              it.set_tensor(inp["index"],q)
            it.invoke()
            qout={}
            for od in outs:
              raw=it.get_tensor(od["index"]);name=name_by_width[int(od["shape"][-1])]
              qout[name]=dequant(raw,od)
              errors[name].append(np.abs(fp[name].detach().cpu().numpy()-qout[name]))
            name={6:"activity_uci_har",18:"activity_pamap2",5:"sleep",1:"heart_rate"}[width]
            target=d["activity"][i] if task in ("uci_har","pamap2") else d["sleep"][i] if task=="sleep" else d["heart_rate"][i]
            a=rows[task];a["y"].append(float(target));a["fp"].append(fp[name].detach().cpu().numpy()[0]);a["q"].append(qout[name][0]);a["ids"].append(str(d["window_id"][i]))
    report={"selected_variant":"B_slip","checkpoint_epoch":ck["epoch"],"split":"held_out_test_only_after_validation_selection","model_sha256":json.loads((RUN/"quantization_report.json").read_text())["model_sha256"],"tasks":{},"output_error":{}}
    for task,a in rows.items():
      y=np.asarray(a["y"]);fp=np.asarray(a["fp"]);q=np.asarray(a["q"]);ids=a["ids"]
      if task=="heart_rate":
        def reg(pred):
          e=pred-y;return {"mae":float(np.mean(np.abs(e))),"rmse":float(np.sqrt(np.mean(e*e)))}
        fp_pred=fp.reshape(-1);q_pred=q.reshape(-1)
        report["tasks"][task]={"samples":len(y),"sample_id_sha256":digest(ids),"fp32":reg(fp_pred),"int8":reg(q_pred),"prediction_agreement_within_1_bpm":float(np.mean(np.abs(fp_pred-q_pred)<=1.0))}
      else:
        fp_pred=fp.argmax(1);q_pred=q.argmax(1);labels=tuple(CLASS_NAMES[task])
        report["tasks"][task]={"samples":len(y),"sample_id_sha256":digest(ids),"fp32":classification_metrics(y.astype(int),fp_pred,labels),"int8":classification_metrics(y.astype(int),q_pred,labels),"prediction_agreement":float(np.mean(fp_pred==q_pred)),"agreement_count":int(np.sum(fp_pred==q_pred))}
    for name,vals in errors.items():
      z=np.concatenate([v.reshape(-1) for v in vals])
      report["output_error"][name]={"mean_absolute_error":float(np.mean(z)),"max_absolute_error":float(np.max(z)),"values":int(z.size)}
    out=RUN/"quantized_test_evaluation.json";out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"tasks":{k:{"samples":v["samples"],"fp32":v["fp32"],"int8":v["int8"],"agreement":v.get("prediction_agreement",v.get("prediction_agreement_within_1_bpm"))} for k,v in report["tasks"].items()},"output_error":report["output_error"]},indent=2))

if __name__=="__main__":main()
