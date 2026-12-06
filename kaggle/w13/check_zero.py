"""Compare completed first-512 checkpoints while other smoke prefixes run."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
import w13_stale_replay as w
from check_state import compare

out=ROOT/'results/w13'
a,b=[w.load_checkpoint(out/f'smoke-{name}.pkl') for name in ('base','zero')]
assert a['source_hashes']==b['source_hashes']==w.source_hashes()
assert a['state']['t']==b['state']['t']==512
assert a['state']['life'].replay_arm=='replay_base' and b['state']['life'].replay_arm=='replay_stale'
assert not a['state']['life'].force_zero and b['state']['life'].force_zero
for field in ('replay_arm','force_zero','replay_audit'):
    setattr(b['state']['life'],field,getattr(a['state']['life'],field))
compare(a['state'],b['state'])
assert torch.equal(a['torch_rng'],b['torch_rng'])
life=a['state']['life']
result=dict(ok=True,source_hashes=w.source_hashes(),seed=164,decisions=512,
    weights_gradients_optimizer_rng_traces_actions_stores_probes_exact=True,
    glances=len(life.glance_log),replay_budget=life.replay_budget)
w.dump(out/'zero-exact.json',result)
print(result)
