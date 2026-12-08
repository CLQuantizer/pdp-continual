"""Finish/recheck cached W14 prefixes using the already measured timing bound."""
import os
import sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONHASHSEED']='0'
if __name__=='__main__' and os.environ.get('_W14_FINISH')!='1':
    os.environ['_W14_FINISH']='1'
    os.execv(sys.executable,[sys.executable]+sys.argv)
from pathlib import Path
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import w14_metaplastic as w

if __name__=='__main__':
    estimate=json.loads((w.ROOT/'results/w14/timing.json').read_text())
    w.timing=lambda:estimate
    payload=w.smoke()
    w.stage(payload)
    w.dump(w.ROOT/'kaggle/w14/plan.json',estimate)
