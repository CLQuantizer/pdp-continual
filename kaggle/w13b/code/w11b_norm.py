"""W11b: remove geometric-mixture temperature (compression principles 2 and 4).

The W11 life, bank own losses, detached See inputs and sleep are imported intact.
Adam learns raw nonnegative weights through their differentiable normalization.
"""
import os
import sys
sys.dont_write_bytecode = True
if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CURIO_LR'] = '0.004'
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if os.environ.get('_W11B_MAIN') != '1':
        os.environ['_W11B_MAIN'] = '1'
        os.execv(sys.executable, [sys.executable] + sys.argv)
import argparse
import hashlib
import json
import math
import pickle
import shutil
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from h32b_mixer import MIX_LR
import w11_deep_cortex as w
ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(132, 138))
CORTICES = ('deep_4_norm',)
L_SCORE = w.L_SCORE
DATASET = 'ezzzzzx/pdp-code-w11b'
CODE_FILES = ('w11b_norm.py',) + w.CODE_FILES
dump = w.dump


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CODE_FILES}


class NonnegativeAdam(torch.optim.Adam):
    @torch.no_grad()
    def step(self, closure=None):
        result = super().step(closure)
        for group in self.param_groups:
            for value in group['params']:
                value.clamp_(min=0)
                if value.sum() == 0:
                    value[0, 0] = 1
        return result


class NormalizedMixer:
    def __init__(self, name, n_sets, n_experts, init):
        assert n_sets == 1
        self.raw = torch.nn.Parameter(init.clone())
        self.opt = NonnegativeAdam([self.raw], lr=MIX_LR)

    @property
    def W(self):
        # Post-step projection makes this nonnegative; handle an externally
        # supplied zero vector too, without ever dividing by zero.
        total = self.raw.sum()
        fallback = torch.zeros_like(self.raw)
        fallback[0, 0] = 1
        return torch.where(total > 0, self.raw / total.clamp_min(torch.finfo(self.raw.dtype).tiny), fallback)


def raw_weights(cortex):
    return cortex.mixer.raw.detach()[0].tolist()


def run_life(seed, cortex='deep_4_norm', **kwargs):
    assert cortex == 'deep_4_norm'
    with patch.object(w, 'GeoMixer', NormalizedMixer), patch.object(w, 'CORTICES', CORTICES), \
         patch.object(w, 'source_hashes', source_hashes), patch.object(w, 'weights', raw_weights):
        return w.run_life(seed, cortex, **kwargs)


def kernel_main(seed, cortex, part, parts, kernel_id, out='/kaggle/working'):
    assert seed in SEEDS and cortex in CORTICES and 1 <= part <= parts <= 64
    slug = f'w11b-{cortex.replace("_", "-")}-s{seed}'
    assert kernel_id == 'ezzzzzx/' + slug + (f'-p{part}' if parts > 1 else '')
    out = Path(out)
    name = f'{cortex}-s{seed}'
    resume = None
    if part > 1:
        hits = list(Path('/kaggle/input').rglob(f'{name}-p{part-1}.pkl'))
        assert len(hits) == 1, 'expected unique exact checkpoint from previous kernel part'
        resume = hits[0]
    end = L_SCORE if part == parts else L_SCORE * part // parts
    cp = out / f'{name}-p{part}.pkl' if part < parts else None
    start = time.perf_counter()
    row = run_life(seed, cortex, checkpoint=cp, resume=resume, stop_at=end)
    payload = dict(seed=seed, cortex=cortex, kernel_id=kernel_id, part=part, parts=parts,
                   workers=1, runs=[row], code_sha256=source_hashes(), wall_s=time.perf_counter()-start)
    if cp:
        payload['checkpoint_sha256'] = hashlib.sha256(cp.read_bytes()).hexdigest()
        payload['checkpoint_file'] = cp.name
    dump(out / f'{name}-p{part}.json', payload)
    print(json.dumps(dict(seed=seed, cortex=cortex, part=part, wall_s=payload['wall_s'],
                          T_open=row.get('T_open'), decision=end)), flush=True)


def stage(payload):
    assert payload['ok'] and payload['source_hashes'] == source_hashes()
    base = ROOT / 'kaggle/w11b'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w11b', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    manifest = []
    for seed in SEEDS:
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w11b-{cortex.replace("_", "-")}-s{seed}' + (f'-p{part}' if parts > 1 else '')
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w11b-')
                folder.mkdir(parents=True, exist_ok=True)
                dump(folder / 'kernel-metadata.json', dict(id=kid, title=slug, code_file='kernel.py',
                    language='python', kernel_type='script', is_private=True, enable_gpu=False,
                    enable_tpu=False, enable_internet=False, dataset_sources=[DATASET],
                    competition_sources=[], kernel_sources=[previous] if previous else [], model_sources=[]))
                src = f'''import os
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
    hits = list(Path('/kaggle/input').rglob('w11b_norm.py'))
    assert len(hits) == 1, 'expected one W11b code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w11b_norm as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)

