"""Bind existing smoke states after a diagnostic-only assertion correction.

Archives every original byte. Requires the complete module AST outside smoke()
to be identical, all other source hashes unchanged, and every adopted saved
experiment state (including parameters, optimizer and RNG) to compare exactly.
Never applies to remote/scored checkpoints.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
import ast,hashlib,json,pickle,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
import w13_stale_replay as w
from check_state import compare
OUT=ROOT/'results/w13';ARCHIVE=OUT/'pre-probe-smoke'

def without_smoke(source):
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if not (isinstance(n,ast.FunctionDef) and n.name=='smoke')]
    return ast.dump(tree,include_attributes=False)

old_source=(ARCHIVE/'w13_stale_replay.py').read_bytes()
new_source=(ROOT/'w13_stale_replay.py').read_bytes()
assert without_smoke(old_source)==without_smoke(new_source)
old=w.load_checkpoint(OUT/'smoke-base.pkl')['source_hashes'];new=w.source_hashes()
assert old['w13_stale_replay.py']==hashlib.sha256(old_source).hexdigest()
assert old.keys()==new.keys()
assert all(old[k]==new[k] for k in old if k!='w13_stale_replay.py')
rows=[]
for path in sorted(OUT.glob('smoke-*.pkl')):
    label=path.stem.removeprefix('smoke-');receipt=OUT/f'smoke-{label}.json'
    assert receipt.exists()
    saved=w.load_checkpoint(path);r=json.loads(receipt.read_text())
    assert r['source_hashes']==old and r['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert not (ARCHIVE/path.name).exists() and not (ARCHIVE/receipt.name).exists()
    shutil.copy2(path,ARCHIVE/path.name);shutil.copy2(receipt,ARCHIVE/receipt.name)
    previous=r['sha256']
    if label!='reference':
        assert saved['source_hashes']==old
        saved['source_hashes']=new
        temp=path.with_suffix('.adopt.tmp')
        with temp.open('wb') as f:pickle.dump(saved,f,protocol=5)
        roundtrip=w.load_checkpoint(temp)
        compare(saved['state'],roundtrip['state'])
        assert saved['config']==roundtrip['config'] and torch.equal(saved['torch_rng'],roundtrip['torch_rng'])
        temp.replace(path)
    else:
        assert saved['source_hashes']==w.prior.source_hashes()
    r['source_hashes']=new;r['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    r['adopted_from']=dict(path=str(ARCHIVE/path.name),sha256=previous,
        proof='complete module AST outside smoke() identical; all other sources unchanged; state exact')
    w.dump(receipt,r)
    rows.append(dict(label=label,old_sha256=previous,new_sha256=r['sha256'],state_exact=True))
w.dump(OUT/'smoke-adoption.json',dict(ok=True,old_source_hashes=old,new_source_hashes=new,
    only_changed_function='smoke',production_module_ast_identical=True,originals_preserved=True,checkpoints=rows))
print(json.dumps(dict(ok=True,adopted=len(rows),production_module_ast_identical=True)),flush=True)
