"""Exercise a known natural old-room visit closure in seven decisions per branch."""
import os
import sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
sys.dont_write_bytecode=True
if __name__=='__main__' and os.environ.get('_W12_VISITS_MAIN')!='1':
    os.environ['_W12_VISITS_MAIN']='1'
    os.execv(sys.executable,[sys.executable]+sys.argv)
import json
import pickle
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
import w12_room_keyed as w
from summarize import validate_visit_contexts
OUT=ROOT/'results/w12'
w.m10._threads()
prior=json.loads((OUT/'pre-amendment-smoke.json').read_text())
rows=[]
for arm,prefix in [('deep_norm','baseline'),('deep_norm_keyed','keyed')]:
    initial=w.load_checkpoint(OUT/f'smoke-{prefix}-mid.pkl')
    assert initial['source_hashes']==prior['source_hashes'] and initial['state']['t']==571
    # Only a test copy is migrated; discard all old 2048-symbol logging buffers.
    initial['source_hashes']=w.source_hashes()
    initial['state']['life'].visit_rows=[]
    initial['state']['life'].pending_exams={}
    branches=[]
    for enabled in (False,True):
        cp=pickle.loads(pickle.dumps(initial,protocol=5))
        cp['state']['life'].forgetting_enabled=enabled
        inp=OUT/f'amend-natural-{prefix}-{enabled}-start.pkl'
        with inp.open('wb') as f:pickle.dump(cp,f,protocol=5)
        path=OUT/f'amend-natural-{prefix}-{enabled}.pkl'
        w.run_life(156,arm,resume=inp,checkpoint=path,stop_at=578)
        branches.append(w.load_checkpoint(path))
    off,on=branches
    w.exact_state(off['state'],on['state'])
    assert torch.equal(off['torch_rng'],on['torch_rng'])
    visits=on['state']['life'].visit_rows
    assert len(visits)==1 and visits[0]['end_t']==577 and visits[0]['exam_symbols']==256
    validate_visit_contexts(dict(choices=on['state']['choices'],input_rooms=on['state']['input_rooms'],visits=visits))
    row=dict(check='natural_visit_logging_exact',cortex=arm,start=571,end=578,
             old_room_visits=len(visits),exam_symbols=256,other_room_counts_verified=True,exact=True)
    rows.append(row);print(json.dumps(row),flush=True)
payload=json.loads((OUT/'smoke.json').read_text())
assert payload['ok'] and payload['source_hashes']==w.source_hashes()
payload['checks']=[r for r in payload['checks'] if r['check']!='natural_visit_logging_exact']+rows
w.dump(OUT/'smoke.json',payload)
