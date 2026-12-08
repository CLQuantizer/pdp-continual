"""Recheck the complete saved seed-180 forced-one prefix without running a life."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import hashlib
import json
import torch
import w14_metaplastic as w
from check_state import compare

if __name__=='__main__':
    w.prior.m10._threads()
    out=w.ROOT/'results/w14'
    saved=[]
    for name in ('base','one'):
        cp=out/f'smoke-{name}.pkl'
        receipt=json.loads((out/f'smoke-{name}.json').read_text())
        assert receipt['source_hashes']==w.source_hashes()
        assert receipt['sha256']==hashlib.sha256(cp.read_bytes()).hexdigest()
        state=w.load_checkpoint(cp)
        assert state['source_hashes']==w.source_hashes() and state['state']['t']==512
        saved.append(state)
    a,b=saved
    obj=b['state']['life'].cortex
    for opt in [bank.opt for bank in obj.layers]+[obj.mixer.opt]:
        del opt.omega;del opt.force_one
        opt.__class__=w.prior.norm.NonnegativeAdam if opt is obj.mixer.opt else torch.optim.Adam
    compare(a['state'],b['state'])
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    result=dict(ok=True,seed=180,decisions=512,all_parameters_optimizer_rng_traces_stores_choices_bits=True,source_hashes=w.source_hashes())
    w.dump(out/'equality-512.json',result)
    print(json.dumps(result),flush=True)
