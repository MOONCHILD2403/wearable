"""Select A or B from validation only and write the selected FP32 checkpoint."""
import hashlib,json
from pathlib import Path
import torch
RUN=Path(__file__).resolve().parent
def main():
    metrics={v:json.loads((RUN/"students"/v/"selected_validation.json").read_text(encoding="utf-8")) for v in ("A_supervised","B_custom_distilled")}
    scores={v:float(x["validation"]["validation_selection_score"]) for v,x in metrics.items()}
    selected=max(scores,key=scores.get)
    # Stable tie-break favors the simpler supervised control.
    if abs(scores["A_supervised"]-scores["B_custom_distilled"])<1e-12:selected="A_supervised"
    source=RUN/"students"/selected/"checkpoint_best.pt";ck=torch.load(source,map_location="cpu",weights_only=False)
    out=RUN/"student1_selected_fp32.pt"
    torch.save({"selected_variant":selected,"epoch":ck["epoch"],"model":ck["model"],"validation":ck["validation"],"source_checkpoint_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"selection_source":"validation only"},out.with_suffix(".tmp"));out.with_suffix(".tmp").replace(out)
    report={"selected_variant":selected,"selected_epoch":ck["epoch"],"validation_scores":scores,"selection_source":"validation only; held-out test not read","selected_checkpoint":str(out),"selected_checkpoint_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"variants":metrics}
    (RUN/"student_selection.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"selected_variant":selected,"epoch":ck["epoch"],"validation_scores":scores,"checkpoint_sha256":report["selected_checkpoint_sha256"]},indent=2))
if __name__=="__main__":main()
