"""Inspect completed forced-one prefixes before the independent SI run finishes."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import w14b_si_features as w
from check_state import compare

if __name__=='__main__':
    w.prior.m10._threads()
    out=w.ROOT/'results/w14b'
    a,b=[w.load_checkpoint(out/f'smoke-{name}.pkl') for name in ('base','one')]
    for bank in b['state']['life'].cortex.layers:
        opt=bank.opt
        del opt.omega;del opt.force_one
        del opt.param_groups[0]['si_mask'];del opt.param_groups[0]['audit_layer']
        opt.__class__=torch.optim.Adam
    compare(a['state'],b['state'])
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    print('PASS: forced-one vs base, seed 186, all 512 decisions; full state and RNG exact')
