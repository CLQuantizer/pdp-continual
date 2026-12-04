"""Short, offline amendment checks; preserve original long-smoke evidence."""
import os
import sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
sys.dont_write_bytecode=True
if __name__=='__main__' and os.environ.get('_W12_AMEND_MAIN')!='1':
    os.environ['_W12_AMEND_MAIN']='1'
    os.execv(sys.executable,[sys.executable]+sys.argv)
import ast
import hashlib
import json
import pickle
import time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import w12_room_keyed as w
from check_resume import compare
from smoke_finish import timing
from summarize import summarize
import dispatch
OUT=ROOT/'results/w12'


def main():
    start=time.perf_counter()
    w.m10._threads()
    prior=json.loads((OUT/'pre-amendment-smoke.json').read_text())
    old_source=(OUT/'pre-amendment-source.py').read_bytes()
    assert prior['ok'] and hashlib.sha256(old_source).hexdigest()==prior['source_hashes']['w12_room_keyed.py']
    assert all(v==w.source_hashes()[k] for k,v in prior['source_hashes'].items() if k!='w12_room_keyed.py')
    def definitions(src):
        return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(src).body
                if isinstance(node,(ast.ClassDef,ast.FunctionDef))}
    before,after=definitions(old_source),definitions((ROOT/'w12_room_keyed.py').read_bytes())
    changed={k for k in before if before[k]!=after[k]}
    assert changed=={'TrackedLife','smoke','stage'},changed
    # Only end_room changes inside TrackedLife. All learning/controller code is identical.
    def methods(src):
        cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='TrackedLife')
        return {n.name:ast.dump(n,include_attributes=False) for n in cls.body if isinstance(n,ast.FunctionDef)}
    a,b=methods(old_source),methods((ROOT/'w12_room_keyed.py').read_bytes())
    assert {k for k in a if a[k]!=b[k]}=={'end_room'}
    payload=dict(ok=False,source_hashes=w.source_hashes(),checks=[],workers=1,L=4096,
        amendment=dict(date='2026-12-04',seeds=list(w.SEEDS),forgetting_symbols=256,margin=1.5,
            prior_evidence='pre-amendment-smoke.json',prior_source_sha256=prior['source_hashes']['w12_room_keyed.py'],
            long_smoke_repeated=False,unchanged_learning_and_controller_ast=True))
    def record(name,**kw):
        row=dict(check=name,**kw);payload['checks'].append(row)
        print(json.dumps(row),flush=True)
    # Prior 512-decision evidence remains under its original hashes. Fresh short runs
    # exercise the current source without re-running the costly initial phase.
    states={}
    for label,arm,kw in [('baseline','deep_norm',{}),('frozen','deep_norm_keyed',dict(frozen=True,audit=True)),
                         ('keyed','deep_norm_keyed',dict(audit=True))]:
        path=OUT/f'amend-{label}-short.pkl'
        w.run_life(156,arm,logging=False,stop_at=8,checkpoint=path,**kw)
        states[label]=w.load_checkpoint(path)
    a,b=states['baseline'],states['frozen']
    for field in ('choices','channels','input_rooms','input_bits','records','sleep_visits'):
        assert a['state'][field]==b['state'][field],field
    ca,cb=a['state']['life'].cortex,b['state']['life'].cortex
    assert all(torch.equal(x,y) for x,y in zip(w.BASE_DEEP.clone_params(ca),w.BASE_DEEP.clone_params(cb)))
    assert ca.live_matches(cb.clone_live()) and torch.equal(a['torch_rng'],b['torch_rng'])
    assert all(not r['changed'] for r in cb.adapter_audit)
    record('frozen_zero_exact',fresh_decisions=8,prior_exact_decisions=512)
    cortex=states['keyed']['state']['life'].cortex
    assert all(r['changed']==[r['slot']] for r in cortex.adapter_audit)
    # Explicit short replay update, in addition to the archived 127 replay updates.
    log=states['keyed']['state']['life'].glance_log[0]
    tokens=np.arange(64)%len(w.m7.ALPHA)
    cortex.learn_glance(tokens,log['channel'],-1,commit=False)
    assert cortex.adapter_audit[-1]['changed']==[cortex.adapter_audit[-1]['slot']]
    record('adapter_locality',fresh_decisions=8,fresh_replay=1,prior_decisions=512,unrelated_changes=0)
    for slot in range(19):
        cortex.reset_slot(slot)
        for layer in cortex.adapters:
            adapter=layer[slot]
            assert torch.count_nonzero(adapter.A)==0 and torch.equal(adapter.B,adapter.initial_B) and not adapter.opt.state
            assert torch.count_nonzero(adapter(torch.ones(2,w.m7.UNITS,dtype=torch.complex64)))==0
    record('birth_reset',all_slots=19,effective_readout_zero=True,prior_natural_births=4)
    for arm,prefix in [('deep_norm','baseline'),('deep_norm_keyed','keyed')]:
        original=w.load_checkpoint(OUT/f'smoke-{prefix}-off.pkl')
        assert original['source_hashes']==prior['source_hashes'] and original['state']['t']==640
        # Explicit test-only migration of logging-disabled smoke state, never used by
        # staged kernels or scored lives; the original checkpoint stays unmodified.
        original['source_hashes']=w.source_hashes()
        initial=OUT/f'amend-{prefix}-start.pkl'
        with initial.open('wb') as f:pickle.dump(original,f,protocol=5)
        end=648
        paths={}
        for enabled in (False,True):
            cp=pickle.loads(pickle.dumps(original,protocol=5))
            cp['state']['life'].forgetting_enabled=enabled
            inp=OUT/f'amend-{prefix}-{enabled}-start.pkl'
            with inp.open('wb') as f:pickle.dump(cp,f,protocol=5)
            path=OUT/f'amend-{prefix}-{enabled}.pkl'
            w.run_life(156,arm,resume=inp,checkpoint=path,stop_at=end)
            paths[enabled]=w.load_checkpoint(path)
        w.exact_state(paths[False]['state'],paths[True]['state'])
        assert torch.equal(paths[False]['torch_rng'],paths[True]['torch_rng'])
        # Exercise both endpoints on an isolated live old-room visit. Verify the
        # prefix against full T_open-order generation, including native RNG coupling.
        probe=pickle.loads(pickle.dumps(paths[True]['state']['life'],protocol=5))
        probe.active_visit=None;probe.pending_exams={};probe.visit_rows=[]
        slot=next(s for s in probe.world.learnable_slots() if end-probe.world.born_at[s]>=512)
        wc=probe.world.copy()
        for s in w.w6.stream_order(wc,wc.learnable_slots()):
            expected=wc.continuation_slot(s,2048)
            if s==slot:break
        frozen=pickle.loads(pickle.dumps(probe,protocol=5))
        probe.begin_room(end-1,slot);probe.end_room(end)
        symbols,row,_=probe.pending_exams[(slot,probe.world.born_at[slot])]
        assert len(symbols)==256 and np.array_equal(symbols,expected[:256])
        probe.begin_room(end,slot)
        assert np.isfinite(row['forgetting_bps']) and row['forgetting_bps']==0
        assert row['exam_symbols']==256
        w.exact_state(vars(frozen),vars(probe))
        record('forgetting_no_life_effect',cortex=arm,start=640,end=end,exact=True,
               real_visits=len(paths[True]['state']['life'].visit_rows),isolated_pair_finite=True,
               exact_256_prefix=True,old_rooms_only=True)
        # Short exact resume from the genuine new-source state.
        mid=OUT/f'amend-{prefix}-mid.pkl';res=OUT/f'amend-{prefix}-resumed.pkl'
        w.run_life(156,arm,resume=OUT/f'amend-{prefix}-True-start.pkl',checkpoint=mid,stop_at=644)
        w.run_life(156,arm,resume=mid,checkpoint=res,stop_at=end)
        resumed=w.load_checkpoint(res)
        compare(paths[True]['state'],resumed['state'])
        assert torch.equal(paths[True]['torch_rng'],resumed['torch_rng'])
        record('exact_resume',cortex=arm,split=644,end=end)
    payload['estimate']=timing()
    record('part_wall_bound',**payload['estimate'])
    payload['ok']=True;payload['wall_s']=time.perf_counter()-start
    w.dump(OUT/'smoke.json',payload)
    w.stage(payload)
    manifest=json.loads((dispatch.BASE/'manifest.json').read_text())
    dispatch.check_layout(manifest,w.source_hashes())
    assert len(list(dispatch.BASE.glob('deep-norm*-s*-p*')))==len(manifest)
    for job in manifest:
        compile((dispatch.BASE/job['folder']/'kernel.py').read_text(),job['folder'],'exec')
    result=summarize(OUT,pending=True)
    assert result['expected_lives']==16 and result['scored_lives']==0
    print(json.dumps(dict(staged_parts=len(manifest),estimate=payload['estimate'],wall_s=payload['wall_s'])),flush=True)


if __name__=='__main__':main()
