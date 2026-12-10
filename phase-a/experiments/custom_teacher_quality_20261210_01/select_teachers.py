"""Choose improved teacher candidates against prior checkpoints using validation only."""
import hashlib,json
from pathlib import Path
import torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PREV=ROOT/'phase-a'/'experiments'/'custom_teachers_student_20261210_01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(kind,val):return float(val['selection_score'])
def main():
    report={"selection_source":"validation only; no test labels read","teachers":{}}
    for kind in ('activity','sleep','hr','wesad'):
        cand_dir=RUN/'teachers'/kind;new_val=json.loads((cand_dir/'selected_validation.json').read_text());old_dir=PREV/'teachers'/kind;old_val=json.loads((old_dir/'selected_validation.json').read_text());new_score=score(kind,new_val['validation']);old_score=score(kind,old_val['validation']);take_new=new_score>old_score
        source_dir=cand_dir if take_new else old_dir;source=source_dir/'checkpoint_best.pt';ck=torch.load(source,map_location='cpu',weights_only=False)
        architecture='original_cnn' if kind=='activity' and take_new else 'tcn';out={"teacher":kind,"source_run":str(source_dir.relative_to(ROOT)),"source_checkpoint_sha256":sha(source),"architecture":architecture,"model":ck['model'],"validation":new_val['validation'] if take_new else old_val['validation'],"selected_epoch":new_val['selected_epoch'] if take_new else old_val['selected_epoch'],"candidate_score":new_score,"prior_score":old_score,"selected_source":"quality_candidate" if take_new else "prior_best"}
        path=cand_dir/'checkpoint_selected.pt';tmp=path.with_suffix('.tmp');torch.save(out,tmp);tmp.replace(path)
        selected={k:v for k,v in out.items() if k!='model'};selected['selected_checkpoint_sha256']=sha(path);report['teachers'][kind]=selected
    (RUN/'teacher_selection.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
