"""W11c replication of W11/W11b; experiment algorithms and constants unchanged.

Compression principles 2 and 4: replicate the normalized cortex in the same life.
Only run selection, artifact identities and common provenance are adapted.
"""
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib
import json
import shutil
import time
from unittest.mock import patch
import w11b_norm as n
w = n.w
ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(144, 156))
CORTICES = ('bank_1', 'deep_4_norm')
L_SCORE = w.L_SCORE
DATASET = 'ezzzzzx/pdp-code-w11c'
CODE_FILES = ('w11c_rep.py',) + n.CODE_FILES
dump = w.dump


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CODE_FILES}


def run_life(seed, cortex, **kwargs):
    assert seed in SEEDS and cortex in CORTICES
    if cortex == 'bank_1':
        with patch.object(w, 'source_hashes', source_hashes):
            return w.run_life(seed, cortex, **kwargs)
    with patch.object(n, 'source_hashes', source_hashes):
        return n.run_life(seed, cortex, **kwargs)


def kernel_main(seed, cortex, part, parts, kernel_id, out='/kaggle/working'):
    assert seed in SEEDS and cortex in CORTICES and 1 <= part <= parts <= 64
    slug = f'w11c-{cortex.replace("_", "-")}-s{seed}'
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
    base = ROOT / 'kaggle/w11c'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w11c', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    manifest = []
    for seed in SEEDS:
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w11c-{cortex.replace("_", "-")}-s{seed}' + (f'-p{part}' if parts > 1 else '')
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w11c-')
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
    hits = list(Path('/kaggle/input').rglob('w11c_rep.py'))
    assert len(hits) == 1, 'expected one W11c code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w11c_rep as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)

