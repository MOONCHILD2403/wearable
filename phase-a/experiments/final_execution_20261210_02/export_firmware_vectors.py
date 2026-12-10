"""Export a small labeled, held-out test set as TFLite int8 C vectors."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import tensorflow as tf
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE_A=ROOT/"phase-a"
sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE_A/"student"));sys.path.insert(0,str(PHASE_A))
from train_controlled import paths_for,load_shard,eligible,CLASS_NAMES

def main():
    it=tf.lite.Interpreter(model_path=str(RUN/"model_int8.tflite"),num_threads=2);it.allocate_tensors();ins=it.get_input_details();outs=it.get_output_details()
    dims={"uci_har":6,"pamap2":18,"sleep":5,"heart_rate":1,"missing_mask":6};selected=[]
    collected={t:[] for t in ("uci_har","pamap2","sleep","heart_rate")}
    for task in collected:
      for path in paths_for(task,"test"):
       d=load_shard(path);ix=eligible(task,d)
       for i in ix:
        collected[task].append((path,d,i))
    rng=np.random.default_rng(80512)
    uci_by_class={c:[] for c in range(6)}
    for path,d,i in collected["uci_har"]:uci_by_class[int(d["activity"][i])].append((path,d,i))
    for c,items in uci_by_class.items():selected.append(("uci_har",items[int(rng.integers(len(items)))],c,CLASS_NAMES["uci_har"][c]))
    for task in ("pamap2","sleep","heart_rate"):
      item=collected[task][int(rng.integers(len(collected[task])))];_,d,i=item
      label=int(d["activity"][i]) if task=="pamap2" else int(d["sleep"][i]) if task=="sleep" else -1
      label_name=CLASS_NAMES[task][label] if label>=0 else "HR"
      selected.append((task,item,label,label_name))
    missing=min(collected["uci_har"],key=lambda item:float(item[1]["valid"][item[2]].mean()))
    _,md,mi=missing;selected.append(("missing_mask",missing,int(md["activity"][mi]),"lowest_valid_fraction"))
    width_to_name={6:"uci",18:"pamap",5:"sleep",1:"hr",16:"latent",10:"quality"}
    insizes={"signal":2560,"valid":2560};vectors=[]
    for task,(path,d,i),label,label_name in selected:
      s=d["signal"][i:i+1].astype(np.float32);v=d["valid"][i:i+1].astype(np.float32)
      for inp in ins:
        src=v if "valid" in inp["name"].lower() else s;q=inp["quantization_parameters"]
        x=np.clip(np.rint(src/q["scales"][0]+q["zero_points"][0]),-128,127).astype(np.int8)
        it.set_tensor(inp["index"],x)
      it.invoke();y={}
      for od in outs:y[width_to_name[int(od["shape"][-1])]]=it.get_tensor(od["index"])[0].astype(np.int8)
      actual=int(d["activity"][i]) if task=="pamap2" else int(d["sleep"][i]) if task=="sleep" else int(d["activity"][i]) if task in ("uci_har","missing_mask") else -1
      vectors.append({"task":task,"label":label_name,"y":actual,"id":str(d["window_id"][i]),"signal":it.get_tensor(next(x["index"] for x in ins if "signal" in x["name"].lower())).reshape(-1),"valid":it.get_tensor(next(x["index"] for x in ins if "valid" in x["name"].lower())).reshape(-1),"out":y,"valid_fraction":float(v.mean())})
    ids=[x["id"] for x in vectors]
    if len(set(ids))!=len(ids):raise RuntimeError("duplicate vector identities")
    dest=ROOT/"virtual-watch"/"firmware_final"/"generated";dest.mkdir(parents=True,exist_ok=True)
    lines=["#ifndef WEARABLE_FINAL_TEST_VECTORS_H_","#define WEARABLE_FINAL_TEST_VECTORS_H_","#include <cstdint>",f"constexpr int kFinalVectorCount = {len(vectors)};",f"constexpr int kFinalInputBytes = {2560};"]
    def array(name,width,values):
      lines.append(f"alignas(16) const int8_t {name}[kFinalVectorCount][{width}] = {{")
      for vec in values:lines.append("  {"+",".join(str(int(v)) for v in vec)+"},")
      lines.append("};")
    array("kFinalSignal",2560,[x["signal"] for x in vectors]);array("kFinalValid",2560,[x["valid"] for x in vectors])
    for key,width in (("uci",6),("pamap",18),("sleep",5),("hr",1),("latent",16),("quality",10)):
      array("kExpected_"+key,width,[x["out"][key] for x in vectors])
    lines.append("const char *const kFinalTask[kFinalVectorCount] = {"+",".join('"'+x["task"]+'"' for x in vectors)+"};")
    lines.append("const char *const kFinalLabel[kFinalVectorCount] = {"+",".join('"'+x["label"]+'"' for x in vectors)+"};")
    lines.append("const int kFinalY[kFinalVectorCount] = {"+",".join(str(x["y"]) for x in vectors)+"};")
    lines.append("const float kFinalValidFraction[kFinalVectorCount] = {"+",".join(f'{x["valid_fraction"]:.8g}f' for x in vectors)+"};")
    lines += ["#endif",""]
    (dest/"final_test_vectors.h").write_text("\n".join(lines),encoding="ascii")
    report={"count":len(vectors),"held_out_test_only":True,"sample_ids":ids,"sample_id_sha256":hashlib.sha256("\n".join(ids).encode()).hexdigest(),"vectors":[{"task":x["task"],"label":x["label"],"y":x["y"],"id":x["id"],"valid_fraction":x["valid_fraction"]} for x in vectors]}
    (dest/"final_test_vectors.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"count":len(vectors),"id_sha256":report["sample_id_sha256"],"tasks":[x["task"] for x in vectors],"header_bytes":(dest/"final_test_vectors.h").stat().st_size}))
if __name__=="__main__":main()
