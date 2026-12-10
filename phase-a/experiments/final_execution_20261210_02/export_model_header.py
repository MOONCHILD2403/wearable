"""Export selected TFLite bytes and quantization contract as C header."""
import json,hashlib
from pathlib import Path
RUN=Path(__file__).resolve().parent
src=RUN/"model_int8.tflite"
report=json.loads((RUN/"quantization_report.json").read_text(encoding="utf-8"))
blob=src.read_bytes()
if hashlib.sha256(blob).hexdigest()!=report["model_sha256"]:
    raise SystemExit("TFLite SHA256 differs from conversion report")
inputs=report["input_tensors"]
by_input={"signal":next(x for x in inputs if "signal" in x["name"]),"valid":next(x for x in inputs if "valid" in x["name"])}
by_width={int(json.loads(k)[-1]):v for k,v in report["outputs_by_shape"].items()}
order=(("activity_uci_har",6),("activity_pamap2",18),("sleep",5),("heart_rate",1),("latent",16),("quality",10))
lines=["#ifndef WEARABLE_STUDENT1_MODEL_INT8_H_","#define WEARABLE_STUDENT1_MODEL_INT8_H_","#include <cstddef>","#include <cstdint>","",f"alignas(16) const unsigned char g_student1_int8_model[{len(blob)}] = {{"]
for i in range(0,len(blob),12):
    lines.append("  "+", ".join(f"0x{b:02x}" for b in blob[i:i+12])+",")
lines += ["};",f"constexpr size_t kStudent1ModelSize = {len(blob)};","constexpr int kStudent1InputShape[3] = {1, 10, 256};"]
for key,d in by_input.items():
    name=key.capitalize()
    lines += [f"constexpr float kStudent1{name}Scale = {d['scale']:.10g}f;",f"constexpr int kStudent1{name}ZeroPoint = {d['zero_point']};"]
for name,width in order:
    d=by_width[width]
    tag="".join(x.capitalize() for x in name.split("_"))
    lines += [f"constexpr int kStudent1{tag}Width = {width};",f"constexpr float kStudent1{tag}Scale = {d['scale']:.10g}f;",f"constexpr int kStudent1{tag}ZeroPoint = {d['zero_point']};"]
lines += ["#endif  // WEARABLE_STUDENT1_MODEL_INT8_H_",""]
out=RUN/"model_int8.h"
out.write_text("\n".join(lines),encoding="ascii")
print(json.dumps({"header":str(out),"model_bytes":len(blob),"header_bytes":out.stat().st_size,"sha256":hashlib.sha256(blob).hexdigest()}))
