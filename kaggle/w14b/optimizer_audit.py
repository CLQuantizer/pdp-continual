"""Offline selective SI formula and serialization regression."""
import os
import sys
sys.dont_write_bytecode=True
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import copy
import pickle
import torch
import w14b_si_features as w

def run():
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(30)
    for forced in (False,True):
        p=[torch.nn.Parameter(torch.randn(11,generator=generator)) for _ in range(2)]
        q=[torch.nn.Parameter(x.detach().clone()) for x in p]
        opt=w.FeatureAdam(p,lr=.004);opt.force_one=forced
        opt.param_groups[0]['si_mask']=(True,False)
        ref=torch.optim.Adam(q,lr=.004)
        omega=torch.zeros_like(p[0])
        for t in range(9):
            for x,y in zip(p,q):x.grad=torch.randn(x.shape,generator=generator);y.grad=x.grad.clone()
            old=q[0].detach().clone()
            scale=torch.ones_like(omega) if forced else w.importance_scale(omega)
            ref.step()
            with torch.no_grad():
                if not forced and torch.any(omega!=0):q[0].copy_(old+scale*(q[0]-old))
                omega.add_((q[0].grad*(q[0]-old)).abs())
            opt.step()
            assert all(torch.equal(x,y) for x,y in zip(p,q))
            assert torch.equal(opt.omega[0],omega)
            assert torch.count_nonzero(opt.omega[1])==0
            for x,y in zip(p,q):
                for key in ('step','exp_avg','exp_avg_sq'):assert torch.equal(opt.state[x][key],ref.state[y][key])
            if t==3:
                p,opt=pickle.loads(pickle.dumps((p,opt),protocol=5))
            if t==6:
                state=copy.deepcopy(opt.state_dict())
                restored=w.FeatureAdam(p,lr=.1);restored.load_state_dict(state);opt=restored
                assert opt.param_groups[0]['si_mask']==(True,False)
                assert opt.force_one==forced
    print('PASS: selective formula, exact readout proposals, Adam moments, pickle, state_dict; both force modes')

if __name__=='__main__':run()
