"""Offline W12 performance and exactness audit (temporary checkpoints in /tmp)."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cProfile, pstats, json, time, pickle, argparse, gc
from unittest.mock import patch
import w12_room_keyed as w

def original():
    # Load the pre-fix definitions into the canonical module so checkpoint classes
    # are identical and only the implementation under test changes.
    exec(compile((ROOT/'results/w12/pre-speed-source.py').read_text(),str(ROOT/'w12_room_keyed.py'),'exec'),w.__dict__)

def run(arm,label,end,profile=False,resume=None):
    prior=dict(decision=0,learn_s=0.,score_s=0.,exam_s=0.,glances=0,replay=0)
    if resume:
        saved=w.load_checkpoint(resume)
        life=saved['state']['life']
        prior=dict(decision=saved['state']['t'],learn_s=life.learn_s,score_s=life.score_s,
                   exam_s=life.exam_wall_s,glances=len(life.glance_log),
                   replay=sum(not r['wake'] for r in life.glance_log))
        del saved,life
    gc.collect()
    w.m10._threads()
    prof=cProfile.Profile()
    start=time.perf_counter()
    cpu_start=time.process_time()
    if profile:prof.enable()
    w.run_life(156,arm,stop_at=end,resume=resume,checkpoint=f'/tmp/w12-speed-{label}.pkl')
    if profile:prof.disable()
    wall=time.perf_counter()-start
    cpu=time.process_time()-cpu_start
    cp=w.load_checkpoint(f'/tmp/w12-speed-{label}.pkl')
    life=cp['state']['life']
    decisions=end-prior['decision']
    row=dict(arm=arm,start_decision=prior['decision'],end_decision=end,decisions=decisions,
             wall_s=wall,per_decision_s=wall/decisions,cpu_s=cpu,
             learn_s=life.learn_s-prior['learn_s'],score_s=life.score_s-prior['score_s'],
             exam_s=life.exam_wall_s-prior['exam_s'],glances=len(life.glance_log)-prior['glances'],
             replay=sum(not r['wake'] for r in life.glance_log)-prior['replay'],
             source_hashes=w.source_hashes())
    if profile:
        stats=pstats.Stats(prof)
        rows=[]
        for (file,line,name),(cc,nc,tt,ct,callers) in stats.stats.items():
            if name in ('logits','forward','learn_glance','score_sequences','_rescore','sleep_decision','unique','_unique_impl','_wrapped_call_impl'):
                rows.append(dict(file=Path(file).name,line=line,name=name,calls=nc,self_s=tt,total_s=ct))
        row['profile']=sorted(rows,key=lambda r:-r['total_s'])
    path=ROOT/f'results/w12/speed-{label}.json'
    path.write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('--original',action='store_true');p.add_argument('--arm',default='deep_norm_keyed');p.add_argument('--end',type=int,default=128);p.add_argument('--profile',action='store_true');p.add_argument('--resume');a=p.parse_args()
    if a.original:original()
    run(a.arm,a.label,a.end,a.profile,a.resume)
