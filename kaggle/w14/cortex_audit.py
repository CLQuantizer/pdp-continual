"""Early forced-one check against the inherited full four-layer learning path."""
import os
import sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
import pickle
from unittest.mock import patch
import numpy as np
import torch
import w14_metaplastic as w
from check_state import compare

if __name__=='__main__':
    w.prior.m10._threads()
    with patch.object(w.prior.w,'GeoMixer',w.prior.norm.NormalizedMixer),patch.object(w.MetaCortex,'force_one_setting',True):
        base=w.prior.w.DeepCortex();one=w.MetaCortex()
    tokens=np.arange(64)%len(w.prior.m7.ALPHA)
    for step in range(2):
        left=base.learn_glance(tokens,step,-1)
        right=one.learn_glance(tokens,step,-1)
        assert np.array_equal(left,right)
        assert all(torch.equal(a,b) for a,b in zip(base.clone_params(),one.clone_params()))
    a,b=[pickle.loads(pickle.dumps(c,protocol=5)) for c in (base,one)]
    for opt in [bank.opt for bank in b.layers]+[b.mixer.opt]:
        assert opt.omega is not None
        del opt.omega;del opt.force_one
        opt.__class__=w.prior.norm.NonnegativeAdam if opt is b.mixer.opt else torch.optim.Adam
    compare(a,b)
    print(json.dumps(dict(ok=True,glances=2,depth=4,all_parameters_optimizer_traces_logits_bits=True)))
