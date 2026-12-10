"""Read held-out test participants after teacher validation selection for readiness."""
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
RUN=Path(__file__).resolve().parent;ROOT=RUN.parents[2];PHASE=ROOT/'phase-a';PREV=PHASE/'experiments'/'custom_teachers_student_20261210_01';sys.path.insert(0,str(RUN));sys.path.insert(0,str(PHASE/'student'))
from custom_data import iter_split_batches,ShardLRU,wesad_labels,TaskIndex
from custom_models import SpecialistTeacher
from train_teachers import NAMES
from metrics import classification_metrics
DEVICE=torch.device('cuda:0');TASKS=('activity_uci','activity_pamap','sleep','hr','wesad');TEACHER={t:('activity' if t.startswith('activity_') else 'hr' if t=='hr' else t) for t in TASKS}
def digest(ids):return hashlib.sha256('\n'.join(ids).encode()).hexdigest()
def main():
    sel=json.loads((RUN/'teacher_selection.json').read_text());audit=json.loads((RUN/'cache_audit.json').read_text());hr=audit['datasets']['ppg_dalia']['train'];mean=float(hr['hr_train_mean_bpm']);std=float(hr['hr_train_std_bpm']);models={}
    for kind,meta in sel['teachers'].items():
        ck=torch.load(RUN/'teachers'/kind/'checkpoint_selected.pt',map_location='cpu',weights_only=False);m=SpecialistTeacher(kind,mean,std,architecture=ck['architecture']).to(DEVICE);m.load_state_dict(ck['model'],strict=True);m.eval();models[kind]=m
    wtest=wesad_labels('test');wtrain=wesad_labels('train');old=json.loads((PREV/'heldout_test_evaluation.json').read_text());res={'selection_source':'teacher checkpoints selected on validation only','test_labels_read_after_teacher_selection':True,'tasks':{}}
    with torch.inference_mode():
      for task in TASKS:
        ys=[];ids=[];pred=[];store=ShardLRU(256);kind=TEACHER[task]
        for b in iter_split_batches(task,'test',128,wtest,store):
            s=torch.from_numpy(b['signal']).to(DEVICE);v=torch.from_numpy(b['valid'].astype(np.float32)).to(DEVICE);o=models[kind](s,v)
            key=('uci_logits' if task=='activity_uci' else 'pamap_logits') if task.startswith('activity_') else 'hr_norm' if task=='hr' else 'logits'
            if task=='hr':p=(o[key].cpu().numpy()*std+mean)
            else:p=o[key].argmax(-1).cpu().numpy()
            ys.extend(b['y'].tolist());ids.extend(b['ids'].tolist());pred.extend(p.tolist())
        if not ids:raise RuntimeError(f'missing test labels for {task}')
        oldtask=old['tasks'][task];idhash=digest(ids)
        if idhash!=oldtask['sample_id_sha256']:raise RuntimeError(f'test sample IDs changed for {task}; refusing comparison')
        if task=='hr':
            e=np.asarray(pred)-np.asarray(ys);metrics={'mae':float(np.mean(np.abs(e))),'rmse':float(np.sqrt(np.mean(e*e)))};prior=oldtask['A_supervised'];baseline=oldtask['majority_or_train_mean_baseline'];delta={'mae_better_by_bpm':prior['mae']-metrics['mae']}
        else:
            metrics=classification_metrics(np.asarray(ys,np.int64),np.asarray(pred,np.int64),tuple(NAMES[task]));ix=TaskIndex(task,'train',wtrain);majority=max(ix.class_counts,key=ix.class_counts.get);bp=np.full(len(ys),majority,dtype=np.int64);baseline=classification_metrics(np.asarray(ys,np.int64),bp,tuple(NAMES[task]));prior=oldtask['A_supervised'];delta={'macro_f1_vs_prior_student':metrics['macro_f1']-prior['macro_f1'],'macro_f1_vs_majority':metrics['macro_f1']-baseline['macro_f1']}
        metrics['samples']=len(ids);metrics['sample_ids']=ids;metrics['sample_id_sha256']=idhash
        res['tasks'][task]={'teacher':metrics,'prior_student_A':prior,'train_majority_or_mean_baseline':baseline,'delta':delta}
    readiness={}
    for task,x in res['tasks'].items():
        if task=='hr':readiness[task]={'beats_train_mean_baseline':x['teacher']['mae']<x['train_majority_or_mean_baseline']['mae'],'heldout_gain_over_prior_student_mae_bpm':x['delta']['mae_better_by_bpm']}
        else:readiness[task]={'beats_train_majority_macro_f1':x['teacher']['macro_f1']>x['train_majority_or_mean_baseline']['macro_f1'],'heldout_gain_over_prior_student_macro_f1':x['delta']['macro_f1_vs_prior_student']}
    res['readiness_gate']=readiness;res['no_arbitrary_threshold_applied']=True;res['uses_test_for_teacher_training_or_selection']=False
    (RUN/'teacher_readiness_test.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({t:{'teacher':{k:v for k,v in x['teacher'].items() if k in ('accuracy','macro_f1','mae','rmse','samples')},'delta':x['delta'],'gate':readiness[t]} for t,x in res['tasks'].items()},indent=2))
if __name__=='__main__':main()
