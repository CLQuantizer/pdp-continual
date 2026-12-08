"""Overlap the base resume audit with the independent SI prefix (two CPUs)."""
import os
import sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
if __name__=='__main__' and os.environ.get('_W14_BASE_RESUME')!='1':
    os.environ['_W14_BASE_RESUME']='1'
    os.execv(sys.executable,[sys.executable]+sys.argv)
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import w14_metaplastic as w
from check_state import compare

if __name__=='__main__':
    out=w.ROOT/'results/w14';initial=out/'smoke-base.pkl'
    w.smoke_job('base-direct','meta_base',False,544,initial)
    w.smoke_job('base-mid','meta_base',False,531,initial)
    w.smoke_job('base-resumed','meta_base',False,544,out/'smoke-base-mid.pkl')
    a,b=[w.load_checkpoint(out/f'smoke-base-{label}.pkl') for label in ('direct','resumed')]
    compare(a['state'],b['state']);assert torch.equal(a['torch_rng'],b['torch_rng'])
    w.dump(out/'base-resume.json',dict(ok=True,start=512,split=531,end=544,source_hashes=w.source_hashes()))
    print('BASE exact resume 512 -> 531 -> 544',flush=True)
