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
import w12_room_keyed as w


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
            if x.grad is not None:
                assert y.grad is not None and torch.equal(x.grad,y.grad),path+'.grad'
        elif isinstance(x,np.ndarray):assert np.array_equal(x,y),path
        elif isinstance(x,np.random.Generator):assert x.bit_generator.state==y.bit_generator.state,path
        elif isinstance(x,torch.optim.Optimizer):same(x.state_dict(),y.state_dict(),path+'.optimizer')
        elif isinstance(x,nn.Module):
            same(x.state_dict(),y.state_dict(),path+'.weights')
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


def run():
    out=ROOT/'results/w12'
    rows=[]
    for arm,prefix in [('deep_norm','baseline'),('deep_norm_keyed','keyed')]:
        a=w.load_checkpoint(out/f'smoke-{prefix}-on.pkl')
        b=w.load_checkpoint(out/f'smoke-{prefix}-resumed.pkl')
        off=w.load_checkpoint(out/f'smoke-{prefix}-off.pkl')
        assert torch.equal(a['torch_rng'],off['torch_rng'])
        w.exact_state(a['state'],off['state'])
        assert a['source_hashes']==b['source_hashes']==w.source_hashes()
        assert a['config']==b['config']
        assert torch.equal(a['torch_rng'],b['torch_rng'])
        compare(a['state'],b['state'])
        rows.append(dict(cortex=arm,split=571,end=a['state']['t'],pending_exams=len(a['state']['life'].pending_exams),
                         all_values_exact=True,logging_rng_and_state_exact=True))
    (out/'resume-audit.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows))


if __name__=='__main__':run()
