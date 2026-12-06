"""Audit exact saved states including pending visit exams and adapter Adam state."""
import json
import pickle
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
import w13_stale_replay as w


def compare(left,right):
    seen=set();keep=[]
    def same(x,y,path='state'):
        if path.rsplit('.',1)[-1] in {'learn_s','score_s','exam_wall_s','previous_wall','clock'}:
            return
        pair=id(x),id(y)
        if pair in seen:return
        seen.add(pair);keep.extend((x,y))
        if isinstance(x,torch.Tensor):
            assert torch.equal(x,y),path
            assert (x.grad is None)==(y.grad is None),path+'.grad presence'
            if x.grad is not None:
                assert y.grad is not None and torch.equal(x.grad,y.grad),path+'.grad'
        elif isinstance(x,np.ndarray):assert np.array_equal(x,y),path
        elif isinstance(x,np.random.Generator):assert x.bit_generator.state==y.bit_generator.state,path
        elif isinstance(x,torch.optim.Optimizer):same(x.state_dict(),y.state_dict(),path+'.optimizer')
        elif isinstance(x,nn.Module):
            same(x.state_dict(),y.state_dict(),path+'.weights')
            same(dict(x.named_parameters()),dict(y.named_parameters()),path+'.parameters_and_gradients')
            if hasattr(x,'opt'):same(x.opt,y.opt,path+'.opt')
            if hasattr(x,'initial_B'):same(x.initial_B,y.initial_B,path+'.initial_B')
        elif isinstance(x,dict):
            assert x.keys()==y.keys(),path
            for k in x:same(x[k],y[k],path+'.'+str(k))
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y),path
            for i,(a,b) in enumerate(zip(x,y)):same(a,b,path+'.'+str(i))
        elif hasattr(x,'__dict__'):same(vars(x),vars(y),path)
        elif hasattr(x,'__slots__'):
            for k in x.__slots__:same(getattr(x,k),getattr(y,k),path+'.'+k)
        else:assert x==y,path
    same(left,right)



def probe_hook(left,right,t):
    """Exercise W12's 256-symbol probes on isolated copies, without learning."""
    import pickle,math
    from unittest.mock import patch
    probes=[]
    for i,original in enumerate((left,right)):
        life=pickle.loads(pickle.dumps(original,protocol=5))
        slot=next(c for c in life.world.learnable_slots() if t-life.world.born_at[c]>=512)
        before=pickle.loads(pickle.dumps(life,protocol=5))
        life.begin_room(t,slot)
        life.end_room(t+1)
        assert life.pending_exams and life.visit_rows[-1]['exam_symbols']==256
        if i==0:life=pickle.loads(pickle.dumps(life,protocol=5))
        life.begin_room(t+2,slot)
        row=life.visit_rows[-1]
        assert row['before_next_t']==t+2 and math.isfinite(row['forgetting_bps'])
        assert row['forgetting_bps']==0
        w.prior.exact_state(vars(before),vars(life))
        probes.append(life)
    compare(vars(probes[0]),vars(probes[1]))
    return dict(check='isolated_probe_hooks_and_pending_serialization',arm=left.replay_arm,
        synthetic_visit=True,symbols=256,before_next_finite=True,forgetting_bps=0.,
        no_learning_or_rng_effect=True,actual_visit_rows=len(left.visit_rows))
