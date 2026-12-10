"""Full-integer TFLite export for the validation-selected Student 1 only."""
import os,json,sys,hashlib,random,time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2");os.environ.setdefault("TQDM_DISABLE","1")
import numpy as np
import tensorflow as tf
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE_A=ROOT/"phase-a"
sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE_A/"student"));sys.path.insert(0,str(PHASE_A))
from student1_tcn import WearableTCN,parameter_count
from train_controlled import CACHE,BIDSLEEP_SUBSET_PATH,CLASS_NAMES

WEIGHTS=RUN/"training"/"B_slip"/"checkpoint_best.pt"
OUT=RUN/"model_int8.tflite";REPORT=RUN/"quantization_report.json";HEADER=RUN/"model_int8.h"
DEVICE=torch.device("cpu");SEED=20261210

class GroupNorm(tf.keras.layers.Layer):
    def __init__(self,groups,epsilon=1e-5,**kwargs):super().__init__(**kwargs);self.groups=groups;self.epsilon=epsilon
    def build(self,input_shape):
        self.channels=int(input_shape[-1]);self.gamma=self.add_weight(name="gamma",shape=(self.channels,),initializer="ones");self.beta=self.add_weight(name="beta",shape=(self.channels,),initializer="zeros")
    def call(self,x):
        shape=tf.shape(x);z=tf.reshape(x,[shape[0],shape[1],self.groups,self.channels//self.groups])
        mean=tf.reduce_mean(z,axis=[1,3],keepdims=True);var=tf.reduce_mean(tf.square(z-mean),axis=[1,3],keepdims=True)
        z=(z-mean)*tf.math.rsqrt(var+self.epsilon);z=tf.reshape(z,shape)
        return z*self.gamma+self.beta

def set_conv(layer,pt):layer.set_weights([pt.weight.detach().cpu().numpy().transpose(2,1,0)])
def set_dense(layer,pt):layer.set_weights([pt.weight.detach().cpu().numpy().T,pt.bias.detach().cpu().numpy()])
def keras_from_checkpoint(model):
    state=model.state_dict()
    sig=tf.keras.Input((10,256),name="signal",dtype=tf.float32);mask=tf.keras.Input((10,256),name="valid",dtype=tf.float32)
    x=tf.keras.layers.Multiply(name="masked_values")([sig,mask]);x=tf.keras.layers.Concatenate(axis=1,name="values_and_mask")([x,mask]);x=tf.keras.layers.Permute((2,1),name="channels_last")(x)
    src=state
    x=tf.keras.layers.ZeroPadding1D((3,3),name="stem_symmetric_pad")(x)
    stem=tf.keras.layers.Conv1D(32,7,strides=2,padding="valid",use_bias=False,name="stem_conv");x=stem(x);set_conv(stem,model.stem[0])
    gn=GroupNorm(8,name="stem_gn");x=gn(x);gn.set_weights([src["stem.1.weight"].numpy(),src["stem.1.bias"].numpy()]);x=tf.keras.layers.ReLU(name="stem_relu")(x)
    for i,dilation in enumerate((1,2,4)):
        prefix=f"block{i}";block=model.blocks[i]
        c1=tf.keras.layers.Conv1D(block.conv1.out_channels,3,padding="same",dilation_rate=dilation,use_bias=False,name=prefix+"_conv1");x1=c1(x);set_conv(c1,block.conv1)
        n1=GroupNorm(8,name=prefix+"_gn1");x1=n1(x1);n1.set_weights([block.norm1.weight.detach().numpy(),block.norm1.bias.detach().numpy()]);x1=tf.keras.layers.ReLU(name=prefix+"_relu1")(x1)
        c2=tf.keras.layers.Conv1D(block.conv2.out_channels,3,padding="same",dilation_rate=dilation,use_bias=False,name=prefix+"_conv2");x1=c2(x1);set_conv(c2,block.conv2)
        n2=GroupNorm(8,name=prefix+"_gn2");x1=n2(x1);n2.set_weights([block.norm2.weight.detach().numpy(),block.norm2.bias.detach().numpy()])
        if isinstance(block.skip,torch.nn.Identity):skip=x
        else:
            sk=tf.keras.layers.Conv1D(block.skip.out_channels,1,padding="valid",use_bias=False,name=prefix+"_skip");skip=sk(x);set_conv(sk,block.skip)
        x=tf.keras.layers.ReLU(name=prefix+"_out")(tf.keras.layers.Add(name=prefix+"_add")([x1,skip]))
    x=tf.keras.layers.Lambda(lambda z:tf.reduce_mean(z,axis=1),name="temporal_mean")(x)
    dense=tf.keras.layers.Dense(64,name="hidden_dense");x=dense(x);set_dense(dense,model.hidden[0]);x=tf.keras.layers.ReLU(name="hidden_relu")(x)
    spec=(("activity_uci_har","activity_uci"),("activity_pamap2","activity_pamap"),("sleep","sleep"),("heart_rate","heart_rate"),("latent","latent"),("quality","quality"))
    outs=[]
    for name,key in spec:
        layer=tf.keras.layers.Dense(src[key+".weight"].shape[0],name=name);outs.append(layer(x));set_dense(layer,torch.nn.Module()) if False else None
        layer.set_weights([src[key+".weight"].detach().numpy().T,src[key+".bias"].detach().numpy()])
    return tf.keras.Model([sig,mask],outs,name="wearable_tcn_student1")

def cal_samples(count=512):
    subset=json.loads(BIDSLEEP_SUBSET_PATH.read_text(encoding="utf-8"))["participants"]
    train_subset={p for p,v in subset.items() if v["split"]=="train"}
    groups={"uci_har":"uci_har","pamap2":"pamap2","bidsleep":"bidsleep","ppg_dalia":"ppg_dalia","wesad":"wesad"}
    rng=np.random.default_rng(SEED);out=[];dataset_counts={};participant_counts={};quotas={ds:count//len(groups)+(i<count%len(groups)) for i,ds in enumerate(groups)}
    for ds in groups:
        paths=sorted((CACHE/ds/"train").glob("*/shard_*.npz"))
        if ds=="bidsleep":paths=[p for p in paths if p.parent.name in train_subset]
        participants=sorted({p.parent.name for p in paths});rng.shuffle(participants)
        take=quotas[ds];before=len(out)
        base,extra=divmod(take,len(participants))
        for person_index,participant in enumerate(participants):
            person_quota=base+(person_index<extra);person_paths=[p for p in paths if p.parent.name==participant]
            candidates=[]
            for p in person_paths:
                with np.load(p,allow_pickle=False) as d:
                    n=len(d["signal"]);valid=np.unpackbits(d["valid_mask_packed"],axis=1,count=2560).reshape(n,10,256)
                    eligible=np.flatnonzero(valid.any(axis=(1,2)));rng.shuffle(eligible)
                    take_here=min(len(eligible),max(0,person_quota-len(candidates)))
                    candidates.extend((d["signal"][i].astype(np.float32),valid[i].astype(np.float32)) for i in eligible[:take_here])
                if len(candidates)>=person_quota:break
            for signal,valid in candidates[:person_quota]:out.append((signal[None],valid[None]))
        dataset_counts[ds]=len(out)-before
        participant_counts[ds]=len(participants)
    if len(out)<count:raise RuntimeError(f"representative set only {len(out)}/{count}")
    rng.shuffle(out);return out[:count],dataset_counts,participant_counts

def qdetail(d):return {"name":d["name"],"shape":[int(v) for v in d["shape"]],"dtype":np.dtype(d["dtype"]).name,"scale":float(d["quantization_parameters"]["scales"][0]),"zero_point":int(d["quantization_parameters"]["zero_points"][0])}
def quantize(t,detail):return np.clip(np.rint(t/detail["quantization_parameters"]["scales"][0]+detail["quantization_parameters"]["zero_points"][0]),-128,127).astype(np.int8)
def dequantize(t,detail):return (t.astype(np.float32)-detail["quantization_parameters"]["zero_points"][0])*detail["quantization_parameters"]["scales"][0]

def resources(model):
    params=parameter_count(model);deployed=sum(p.numel() for n,p in model.named_parameters() if not n.startswith(("stats.","projection.")))
    macs=0;acts=[];hooks=[]
    train_only={id(m) for parent in (model.stats,model.projection) for m in parent.modules()}
    def hook(mod,inp,out):
        nonlocal macs
        if id(mod) in train_only:return
        if isinstance(out,torch.Tensor):acts.append(int(out.numel()*out.element_size()))
        if isinstance(mod,torch.nn.Conv1d):
            macs+=int(out.shape[0]*out.shape[-1]*mod.out_channels*(mod.in_channels//mod.groups)*mod.kernel_size[0])
        elif isinstance(mod,torch.nn.Linear) and isinstance(out,torch.Tensor):macs+=int(out.numel()*mod.in_features)
    for m in model.modules():
        if id(m) in train_only:continue
        if isinstance(m,(torch.nn.Conv1d,torch.nn.Linear)):hooks.append(m.register_forward_hook(hook))
    for m in model.modules():
        if id(m) in train_only:continue
        if isinstance(m,(torch.nn.GroupNorm,torch.nn.ReLU,torch.nn.Sequential)):hooks.append(m.register_forward_hook(hook))
    with torch.inference_mode():model(torch.zeros(1,10,256),torch.ones(1,10,256))
    for h in hooks:h.remove()
    return {"source_parameters_including_training_heads":params,"deployment_parameters_excluding_projection_and_stats_heads":deployed,"macs_per_window":macs,
            "activation_bytes_cumulative_layer_outputs_upper_bound":sum(acts),"largest_single_layer_output_bytes":max(acts,default=0),"activation_bytes_note":"Hook-based bound sums layer outputs; TFLM arena is the deployment peak-allocation measure."}

def main():
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0");tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    selection=json.loads((RUN/"model_comparison_validation.json").read_text(encoding="utf-8"));variant=selection["selected_variant"]
    if variant!="B_slip":raise RuntimeError(f"unexpected validation selection {variant}")
    ckpt=torch.load(WEIGHTS,map_location="cpu",weights_only=False);audit=json.loads((RUN/"training_data_audit.json").read_text())
    hr=audit["datasets"]["ppg_dalia"];model=WearableTCN(hr_mean=hr["hr_train_mean_bpm"],hr_std=hr["hr_train_std_bpm"]);model.load_state_dict(ckpt["model"],strict=True);model.eval()
    keras_model=keras_from_checkpoint(model)
    # Verify the port on one deterministic training window before conversion.
    smoke,_,_=cal_samples(5);sample=smoke[0];pt=model(torch.from_numpy(sample[0]),torch.from_numpy(sample[1]))
    kt=keras_model([sample[0],sample[1]],training=False)
    parity={name:float(np.max(np.abs(pt[name].detach().numpy()-val.numpy()))) for name,val in zip(("activity_uci_har","activity_pamap2","sleep","heart_rate","latent","quality"),kt)}
    if max(parity.values())>2e-4:raise RuntimeError(f"PyTorch/Keras port mismatch: {parity}")
    calibration,calibration_counts,calibration_participants=cal_samples(512)
    converter=tf.lite.TFLiteConverter.from_keras_model(keras_model);converter.optimizations=[tf.lite.Optimize.DEFAULT]
    converter.representative_dataset=lambda:([s,m] for s,m in calibration)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
    model_bytes=converter.convert();tmp=OUT.with_suffix(".tmp");tmp.write_bytes(model_bytes);tmp.replace(OUT)
    interpreter=tf.lite.Interpreter(model_content=model_bytes,num_threads=2);interpreter.allocate_tensors()
    inputs=interpreter.get_input_details();outputs=interpreter.get_output_details();ops=sorted({x["op_name"] for x in interpreter._get_ops_details()}-{"DELEGATE"})
    names=("activity_uci_har","activity_pamap2","sleep","heart_rate","latent","quality")
    if any(np.dtype(x["dtype"])!=np.int8 for x in inputs+outputs):raise RuntimeError("full integer model has non-int8 input/output")
    resources_report=resources(model)
    report={"selected_variant":variant,"checkpoint":str(WEIGHTS),"checkpoint_epoch":ckpt["epoch"],"calibration_split":"train_only","calibration_windows":len(calibration),
        "calibration_dataset_counts":calibration_counts,"calibration_training_participant_counts":calibration_participants,"keras_port_max_abs_error_by_output":parity,
        "model_size_bytes":len(model_bytes),"model_sha256":hashlib.sha256(model_bytes).hexdigest(),"input_tensors":[qdetail(x) for x in inputs],
        "outputs_by_shape":{str([int(v) for v in x["shape"]]):qdetail(x) for x in outputs},"expected_output_order":list(names),"operator_list":ops,
        "float_operators":[],"parameter_macs_activation":resources_report,"tensorflow_version":tf.__version__,"conversion":"TFLITE_BUILTINS_INT8; input/output int8"}
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"size":len(model_bytes),"sha256":report["model_sha256"],"inputs":report["input_tensors"],"outputs":report["outputs_by_shape"],"ops":ops,"resources":resources_report,"keras_parity":parity},indent=2))
if __name__=="__main__":main()
