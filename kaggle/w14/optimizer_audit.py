"""Independent scalar arithmetic, locality, optimizer and pickle-resume checks."""
import os
import sys
sys.dont_write_bytecode=True
os.environ['CURIO_LR']='0.004'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import copy
import json
import pickle
import torch
import w14_metaplastic as w


def run():
    torch.set_num_threads(1)
    p=torch.nn.Parameter(torch.tensor([1.,2.,3.],dtype=torch.float64))
    q=torch.nn.Parameter(torch.tensor([4.,5.],dtype=torch.float64))
    opt=w.MetaAdam([p,q],lr=.004)
    empty=pickle.loads(pickle.dumps(opt,protocol=5))
    for x in empty.param_groups[0]['params']:x.grad=torch.ones_like(x)
    empty.step()
    assert empty.omega is not None
    reference=[torch.nn.Parameter(x.detach().clone()) for x in (p,q)]
    adam=torch.optim.Adam(reference,lr=.004)
    omega=[torch.zeros_like(p),torch.zeros_like(q)]
    for step in range(4):
        for i,(x,y) in enumerate(zip((p,q),reference)):
            x.grad=torch.arange(x.numel(),dtype=x.dtype)+step+1+i
            y.grad=x.grad.clone()
        old=[x.detach().clone() for x in (p,q)]
        # Adam's moments evolve independently of the scaled displacement.
        with torch.no_grad():
            for x,y in zip((p,q),reference):y.copy_(x)
        adam.step();opt.step()
        for i,(x,y) in enumerate(zip((p,q),reference)):
            scales=[1/(1+float(v)/float(omega[i].mean())) if omega[i].mean()>0 else 1. for v in omega[i]]
            expected=torch.tensor([float(a)+s*(float(b)-float(a)) for a,b,s in zip(old[i],y.detach(),scales)],dtype=x.dtype)
            assert torch.equal(x,expected)
            omega[i]+=(x.grad*(x.detach()-old[i])).abs()
            assert torch.equal(opt.omega[i],omega[i])
    # Changing another tensor's history cannot change this tensor's scale/update.
    saved=pickle.loads(pickle.dumps(opt,protocol=5))
    assert torch.equal(saved.omega[0],opt.omega[0])
    a=copy.deepcopy(saved);b=copy.deepcopy(saved)
    b.omega[1].mul_(1e10)
    for oa in (a,b):
        for group in oa.param_groups:
            for x in group['params']:x.grad=torch.ones_like(x)
        oa.step()
    assert torch.equal(a.param_groups[0]['params'][0],b.param_groups[0]['params'][0])
    for got,want in zip(saved.omega,opt.omega):assert torch.equal(got,want)
    loaded=w.MetaAdam([torch.nn.Parameter(x.detach().clone()) for x in (p,q)],lr=.004)
    loaded.load_state_dict(copy.deepcopy(opt.state_dict()))
    for got,want in zip(loaded.omega,opt.omega):assert torch.equal(got,want)
    # A zero gradient still has an Adam momentum displacement. Scale that
    # displacement, while accumulating zero importance for this step.
    prev=p.detach().clone();history=opt.omega[0].clone()
    for x in (p,q):x.grad=torch.zeros_like(x)
    opt.step()
    assert not torch.equal(p,prev) and torch.equal(opt.omega[0],history)
    # Mixer proposals include the baseline projection. Convex coordinate steps
    # remain feasible even when the baseline proposal hits zero.
    raw=torch.nn.Parameter(torch.tensor([[1.,0.,0.,0.]]))
    mix=w.MetaNonnegativeAdam([raw],lr=.004)
    for _ in range(5):
        raw.grad=torch.tensor([[1.,-2.,3.,-4.]])
        mix.step()
        assert (raw>=0).all() and raw.sum()>0
    clone=pickle.loads(pickle.dumps(mix,protocol=5))
    assert torch.equal(clone.omega[0],mix.omega[0])
    print(json.dumps(dict(ok=True,momentum_displacement=True,mixer_feasible=True,scalar_formula=True,other_tensor_history_independent=True,pickle_importance=True,state_dict_importance=True)))

if __name__=='__main__':run()
