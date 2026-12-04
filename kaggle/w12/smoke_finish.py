"""Finish the W12 smoke from its hash-bound 512-decision checkpoints.

Uses 512..576 for the logging comparison, extending to 640 only if a room has
not returned yet. Neither the experiment code nor any scoring bar is changed.
"""
import os
import sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
if __name__=='__main__' and os.environ.get('_W12_FINISH_MAIN')!='1':
    os.environ['_W12_FINISH_MAIN']='1'
    os.execv(sys.executable,[sys.executable]+sys.argv)
import hashlib
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import w12_room_keyed as w
from check_resume import compare
from summarize import validate_visit_contexts
OUT=ROOT/'results/w12'


def finish_pair(arm,prefix):
    w.m10._threads()
    initial=OUT/f'smoke-{prefix}512.pkl'
    saved=w.load_checkpoint(initial)
    assert saved['source_hashes']==w.source_hashes() and saved['state']['t']==512
    assert not saved['state']['life'].forgetting_enabled
    start=time.perf_counter()
    def run(label,resume,end):
        path=OUT/f'smoke-{prefix}-{label}.pkl'
        if path.exists():
            cached=w.load_checkpoint(path)
            if (cached['source_hashes']==w.source_hashes() and cached['config']==saved['config']
                    and cached['state']['t']==end
                    and cached['state']['life'].forgetting_enabled==(label!='off')):
                print(f'SMOKE cached {prefix}-{label} at {end}',flush=True)
                return path,cached
        w.run_life(156,arm,resume=resume,checkpoint=path,stop_at=end)
        return path,w.load_checkpoint(path)
    saved['state']['life'].forgetting_enabled=True
    on_start=OUT/f'smoke-{prefix}-logging-start.pkl'
    with on_start.open('wb') as f:pickle.dump(saved,f,protocol=5)
    existing=[OUT/f'smoke-{prefix}-{label}.pkl' for label in ('off','on')]
    end=640 if all(p.exists() and w.load_checkpoint(p)['state']['t']==640 for p in existing) else 576
    off_path,off=run('off',initial,end)
    on_path,on=run('on',on_start,end)
    paired=[r for r in on['state']['life'].visit_rows if r['forgetting_bps'] is not None]
    if not paired and end<640:
        end=640
        off_path,off=run('off',off_path,end)
        on_path,on=run('on',on_path,end)
        paired=[r for r in on['state']['life'].visit_rows if r['forgetting_bps'] is not None]
    assert on['state']['life'].visit_rows
    assert all(math.isfinite(r['end_bits']) for r in on['state']['life'].visit_rows)
    assert all(math.isfinite(r['forgetting_bps']) for r in paired)
    w.exact_state(off['state'],on['state'])
    assert torch.equal(off['torch_rng'],on['torch_rng'])
    validate_visit_contexts(dict(choices=on['state']['choices'],input_rooms=on['state']['input_rooms'],
                                visits=on['state']['life'].visit_rows))
    first=dict(check='forgetting_no_life_effect',cortex=arm,through=end,
        visits=len(on['state']['life'].visit_rows),paired=len(paired),exact=True,other_room_counts_verified=True)
    print(json.dumps(first),flush=True)
    mid_path,mid=run('mid',on_start,571)
    resumed_path,resumed=run('resumed',mid_path,end)
    compare(on['state'],resumed['state'])
    assert torch.equal(on['torch_rng'],resumed['torch_rng'])
    second=dict(check='exact_resume',cortex=arm,split=571,end=end,
        parameters_optimizer_rng_traces=True,pending_exam_buffers_exact=True)
    print(json.dumps(second),flush=True)
    # Censored visits remain censored in the real logs. Independently exercise
    # a pending before-next hook on copies, then compare both serialization paths.
    probes=[]
    for cp in (on,resumed):
        probe=pickle.loads(pickle.dumps(cp['state']['life'],protocol=5))
        before=pickle.loads(pickle.dumps(probe,protocol=5))
        key=sorted(probe.pending_exams)[0]
        row=probe.pending_exams[key][1]
        assert row['age']>=512
        probe.begin_room(end,key[0])
        assert row['before_next_t']==end and math.isfinite(row['forgetting_bps'])
        w.exact_state(vars(before),vars(probe))
        probes.append(probe)
    compare(vars(probes[0]),vars(probes[1]))
    third=dict(check='finite_before_next_hook_on_isolated_copies',cortex=arm,
        synthetic_next_visit=True,finite=True,no_learning=True,resume_hook_exact=True,
        real_log_pairs=len(paired),actual_unreturned_visits=sum(r['before_next_t'] is None for r in on['state']['life'].visit_rows))
    print(json.dumps(third),flush=True)
    return [first,second,third],dict(cortex=arm,wall_s=time.perf_counter()-start,
        end=end,extra_exam_wall_s=on['state']['life'].exam_wall_s)


def timing():
    estimates,parts,bounds,timings={},{},{},{}
    for arm in w.CORTICES:
        with patch.object(w.w,'GeoMixer',w.norm.NormalizedMixer):
            obj=w.BASE_DEEP() if arm=='deep_norm' else w.KeyedCortex()
        tok=np.arange(64)%len(w.m7.ALPHA)
        start=time.perf_counter();obj.learn_glance(tok,0,-1);learn=time.perf_counter()-start
        def rate(batch,length,one_room=False):
            x=torch.arange(batch*length).reshape(batch,length)%len(w.m7.ALPHA)
            tick=time.perf_counter()
            channels=torch.zeros(batch,dtype=torch.long) if one_room else torch.arange(batch)%19
            obj.score_sequences(x,torch.full((batch,),-1),channels)
            return time.perf_counter()-tick
        one,room,store,exams,visit=rate(1,64),rate(w.m7.R,64,one_room=True),rate(18*w.m7.R,64),rate(18,2048),rate(1,w.FORGETTING_SYMBOLS)
        per=learn+max(3*room+one,store)+store/128
        for count in range(1,65):
            size=math.ceil(4096/count)
            cp=min(8,math.ceil(size/512)+1)
            visit_exams=4*math.ceil(size/8)+2*math.ceil(size/128)+10
            bound=30+w.PART_MARGIN*(size*per+visit_exams*visit+cp*exams)
            if bound<=3600:
                parts[arm]=count;bounds[arm]=bound;break
        else:raise RuntimeError('cannot bound part below 60 minutes')
        estimates[arm]=30+w.PART_MARGIN*(4096*per+(4*math.ceil(4096/8)+2*32+10)*visit+8*exams)
        timings[arm]=dict(learn_s=learn,one_s=one,room_s=room,full_store_s=store,
            checkpoint_s=exams,visit_exam_s=visit,per_decision_s=per,part_extra_exam_bound=visit_exams)
    return dict(parts=parts,segment_wall_s=bounds,kernel_wall_s=estimates,timing=timings,
                limit_s=3600,margin=w.PART_MARGIN,startup_s=30)


def ensure_initial_phase():
    OUT.mkdir(parents=True,exist_ok=True)
    required={'W11b_and_frozen_keyed_exact','slot_checksums_512'}
    path=OUT/'smoke.json'
    if path.exists():
        current=json.loads(path.read_text())
        if current.get('source_hashes')==w.source_hashes() and required <= {r['check'] for r in current.get('checks',[])}:
            return current
    payload=dict(ok=False,source_hashes=w.source_hashes(),checks=[],workers=1,L=4096)
    tasks=[('w11b',None,dict(stop_at=512)),
           ('baseline512','deep_norm',dict(stop_at=512,logging=False)),
           ('frozen512','deep_norm_keyed',dict(stop_at=512,logging=False,frozen=True,audit=True)),
           ('keyed512','deep_norm_keyed',dict(stop_at=512,logging=False,audit=True))]
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        futures=[pool.submit(w.smoke_job,str(OUT),label,arm,kw) for label,arm,kw in tasks]
        for future in futures:future.result()
    a=w.load_checkpoint(OUT/'smoke-w11b.pkl')['state']
    b=w.load_checkpoint(OUT/'smoke-baseline512.pkl')['state']
    c=w.load_checkpoint(OUT/'smoke-frozen512.pkl')['state']
    for field in ('choices','channels','input_rooms','input_bits','records','sleep_visits'):
        assert a[field]==b[field]==c[field],field
    for field in ('glance_log','preq_bits','preq_symbols'):
        assert getattr(a['life'],field)==getattr(b['life'],field)==getattr(c['life'],field),field
    for left,right in ((a['life'].cortex,b['life'].cortex),(b['life'].cortex,c['life'].cortex)):
        assert all(torch.equal(x,y) for x,y in zip(w.BASE_DEEP.clone_params(left),w.BASE_DEEP.clone_params(right)))
        assert left.live_matches(right.clone_live())
    assert all(not r['changed'] for r in c['life'].cortex.adapter_audit)
    payload['checks'].append(dict(check='W11b_and_frozen_keyed_exact',seed=156,decisions=512,
                                  glances=len(c['life'].glance_log),max_bits_abs=0))
    active=w.load_checkpoint(OUT/'smoke-keyed512.pkl')['state']['life'].cortex.adapter_audit
    assert len(active)==512 and any(not r['wake'] for r in active)
    assert all(r['changed']==[r['slot']] for r in active)
    payload['checks'].append(dict(check='slot_checksums_512',decisions=512,glances=len(active),
        wake=sum(r['wake'] for r in active),replay=sum(not r['wake'] for r in active),unrelated_changes=0))
    w.dump(path,payload)
    return payload


def main():
    w.m10._threads()
    payload=ensure_initial_phase()
    assert payload['source_hashes']==w.source_hashes()
    required={'W11b_and_frozen_keyed_exact','slot_checksums_512'}
    assert required <= {r['check'] for r in payload['checks']}
    for label,arm in [('baseline512','deep_norm'),('frozen512','deep_norm_keyed'),('keyed512','deep_norm_keyed')]:
        receipt=json.loads((OUT/f'smoke-{label}-receipt.json').read_text())
        cp=OUT/f'smoke-{label}.pkl'
        assert receipt['hashes']==w.source_hashes()
        assert receipt['checkpoint_sha256']==hashlib.sha256(cp.read_bytes()).hexdigest()
    receipts={name:json.loads((OUT/f'smoke-{name}-receipt.json').read_text())
              for name in ('w11b','baseline512','frozen512','keyed512')}
    first_wall=max(receipts[n]['wall_s'] for n in ('w11b','baseline512'))+max(
        receipts[n]['wall_s'] for n in ('frozen512','keyed512'))
    first_epoch=min((OUT/f'smoke-{n}-receipt.json').stat().st_mtime-receipts[n]['wall_s'] for n in receipts)
    start=time.perf_counter()
    payload.pop('error',None)
    payload['continuation']=dict(runner='kaggle/w12/smoke_finish.py',runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reason='Bound remaining local smoke to 64 decisions after completing both 512-decision requirements; extend only if no completed visit pair.',
        local_workers=2,first_phase_wall_s=first_wall,
        first_phase_wall_basis='Sum of measured maxima of the two parallel 512-decision phases; excludes pool startup.')
    def record(row):
        payload['checks'].append(row);print(json.dumps(row),flush=True);w.dump(OUT/'smoke.json',payload)
    try:
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
            futures=[pool.submit(finish_pair,arm,prefix) for arm,prefix in [('deep_norm','baseline'),('deep_norm_keyed','keyed')]]
            measured=[]
            for f in futures:
                rows,measure=f.result();measured.append(measure)
                for row in rows:record(row)
        payload['continuation']['measured']=measured
        life=w.load_checkpoint(OUT/'smoke-keyed512.pkl')['state']['life']
        for c in range(19):
            life.cortex.reset_slot(c)
            for layer in life.cortex.adapters:
                a=layer[c]
                assert torch.count_nonzero(a.A)==0 and torch.equal(a.B,a.initial_B) and not a.opt.state
                assert torch.count_nonzero(a(torch.ones(2,w.m7.UNITS,dtype=torch.complex64)))==0
        assert len(life.reset_log)==4 and all(r['zero'] for r in life.reset_log)
        record(dict(check='birth_reset',natural_births=4,all_slots_checked=19,zero_effective_readout=True))
        payload['estimate']=timing()
        record(dict(check='part_wall_bound',**payload['estimate']))
        assert payload['source_hashes']==w.source_hashes()
        payload['ok']=True
    except BaseException as exc:
        payload['error']=repr(exc);raise
    finally:
        payload['continuation']['wall_s']=time.perf_counter()-start
        payload['wall_s']=time.time()-first_epoch
        payload['wall_s_basis']='Elapsed since earliest successful 512-phase start, inferred from receipt completion mtime minus measured phase wall; includes subsequent pauses.'
        w.dump(OUT/'smoke.json',payload)
    w.stage(payload)


if __name__=='__main__':
    if sys.argv[1:]==['--initial-only']:
        ensure_initial_phase()
    else:
        main()
