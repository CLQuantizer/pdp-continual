import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CURIO_LR'] = '0.004'
os.environ['PYTHONHASHSEED'] = '0'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
if os.environ.get('_W11_KERNEL') != '1':
    os.environ['_W11_KERNEL'] = '1'
    os.execv(sys.executable, [sys.executable] + sys.argv)
if __name__ == '__main__':
    hits = list(Path('/kaggle/input').rglob('w13_stale_replay.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w13_stale_replay as w11
    w11.kernel_main(167, 'replay_stale', 10, 14, 'ezzzzzx/w13-replay-stale-s167-p10')
