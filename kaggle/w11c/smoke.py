"""Offline production-length prefixes and exact split-resume on seed 144."""
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CURIO_LR'] = '0.004'
os.environ['PYTHONHASHSEED'] = '0'
if os.environ.get('_W11C_SMOKE') != '1':
    os.environ['_W11C_SMOKE'] = '1'
    os.execv(sys.executable, [sys.executable] + sys.argv)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import gc
import json
import pickle
import time
import numpy as np
import torch
import w11c_rep as rep
from check_checkpoint import equal_values
OUT = rep.ROOT / 'results/w11c'
PARTS = {'bank_1': 2, 'deep_4_norm': 8}


def estimate():
    bounds, rates, provenance = {}, {}, []
    for cortex, experiment in [('bank_1','w11'),('deep_4_norm','w11b')]:
        path=rep.ROOT/f'results/{experiment}/results.json'
        old=json.loads(path.read_text())
        rows=[r for r in old['kernels'] if r['cortex']==cortex]
        assert rows
        rates[cortex]=max(r['wall_s']/(4096*r['part']//r['parts']-4096*(r['part']-1)//r['parts']) for r in rows)
        bounds[cortex]=rates[cortex]*(4096//PARTS[cortex])*1.5
        provenance.append(dict(path=str(path.relative_to(rep.ROOT)),sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest(),cortex=cortex,parts=len(rows)))
    assert all(v<=3600 for v in bounds.values())
    return dict(parts=PARTS,segment_wall_s=bounds,measured_worst_decision_rate_s=rates,
        limit_s=3600,margin=1.5,basis='slowest fetched W11 bank_1 / W11b deep_4_norm part rates, with 50% margin',provenance=provenance)


def prefix(cortex):
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    hashes=rep.source_hashes()
    end=4096//PARTS[cortex]
    full_path=OUT/f'smoke-{cortex}-full.pkl'
    split_path=OUT/f'smoke-{cortex}-split.pkl'
    resumed_path=OUT/f'smoke-{cortex}-resumed.pkl'
    def run(path,stop,resume=None):
        if path.exists():
            with path.open('rb') as f: saved=pickle.load(f)
            assert saved['source_hashes']==hashes
            assert saved['config']==(144,cortex,4096,True,None)
            assert saved['state']['t']==stop
            if path==full_path:
                row=json.loads((OUT/f'smoke-{cortex}-part1.json').read_text())
            else:
                row=dict(seed=144,cortex=cortex,complete=False,decision=stop)
            print(json.dumps(dict(cortex=cortex,stop=stop,reused_hash_checked_checkpoint=True)),flush=True)
            return row,saved
        tick=time.perf_counter()
        row=rep.run_life(144,cortex,checkpoint=path,stop_at=stop,resume=resume)
        with path.open('rb') as f: saved=pickle.load(f)
        print(json.dumps(dict(cortex=cortex,stop=stop,resume=resume is not None,wall_s=time.perf_counter()-tick)),flush=True)
        return row,saved
    print(f'START {cortex} production first part to {end}',flush=True)
    row,full=run(full_path,end)
    measured=row['segment_wall_s']
    rep.dump(OUT/f'smoke-{cortex}-part1.json',row)
    life=full['state']['life']
    assert full['state']['t']==end and full['state']['records'][0]['decision']==512
    assert life.preq_symbols == sum(g['n'] for g in life.glance_log if g['preq'])
    assert np.isclose(life.preq_bits,sum(g['bits'] for g in life.glance_log if g['preq']),rtol=1e-14,atol=1e-9)
    print(f'START {cortex} split at 253 and resume to {end}',flush=True)
    _,split=run(split_path,253)
    split_boundary=dict(sleep_left=split['state']['sleep_left'],pending_visit=split['state']['visit_pending'],pending_plan=len(split['state']['plan']))
    del split
    gc.collect()
    _,resumed=run(resumed_path,end,split_path)
    for saved in (full,resumed):
        saved['state'].pop('previous_wall')
        saved['state']['clock'].pop('eval')
        saved['state']['life'].learn_s=0.
        saved['state']['life'].score_s=0.
    equal_values(full,resumed)
    a,b=full['state']['life'].cortex,resumed['state']['life'].cortex
    tokens=np.arange(rep.w.m7.CHUNK,dtype=np.int64)%len(rep.w.m7.ALPHA)
    for commit in (True,False):
        x=a.learn_glance(tokens,0,a.prev_symbol,state=None if commit else a.zero_state(),commit=commit)
        y=b.learn_glance(tokens,0,b.prev_symbol,state=None if commit else b.zero_state(),commit=commit)
        assert np.array_equal(x,y)
        equal_values(a,b)
    assert hashes==rep.source_hashes()
    result=dict(ok=True,seed=144,cortex=cortex,decisions=end,split=253,source_hashes=hashes,
        first_exam_decision=512,split_boundary=split_boundary,all_saved_values_exact=True,next_wake_and_replay_exact=True,
        max_bits_abs=0,measured_local_part_s=measured,wall_s=time.perf_counter()-start,
        excluded_diagnostic_clocks=['previous_wall','clock.eval','life.learn_s','life.score_s'])
    rep.dump(OUT/f'smoke-{cortex}.json',result)
    print(json.dumps(result),flush=True)
    for path in (full_path,split_path,resumed_path): path.unlink()


def finish():
    checks=[json.loads((OUT/f'smoke-{c}.json').read_text()) for c in rep.CORTICES]
    assert all(c['ok'] and c['source_hashes']==rep.source_hashes() for c in checks)
    plan=estimate()
    plan['measured_local_part_s']={c['cortex']:c['measured_local_part_s'] for c in checks}
    payload=dict(ok=True,workers=1,L=4096,source_hashes=rep.source_hashes(),checks=checks,estimate=plan)
    rep.dump(OUT/'smoke.json',payload)
    rep.stage(payload)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cortex',choices=rep.CORTICES); p.add_argument('--finish',action='store_true')
    args=p.parse_args()
    if args.finish: finish()
    else:
        assert args.cortex
        prefix(args.cortex)
