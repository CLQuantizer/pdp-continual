"""Offline profiling and exact prefix proof; original implementation is preserved."""
import ast
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import w13b_dose as w
OUT=ROOT/'results/w13b'
ORIGINAL=OUT/'profile-first/original_w13b_dose.py'

def original_sleep():
    tree=ast.parse(ORIGINAL.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ReplayLife')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sleep_decision')
    scope=dict(vars(w))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(ORIGINAL),'exec'),scope)
    return scope['sleep_decision']

def checker():
    spec=importlib.util.spec_from_file_location('w13b_check',ROOT/'kaggle/w13/check_state.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def fork_sleep_free_prefix(label,arm,dose,reference,path,receipt_path):
    """Fork a proven common wake-only prefix; never used for scored lives."""
    proof=json.loads((OUT/'optimization-exact.json').read_text())
    assert len(proof)==2 and all(r['decisions']==256 and r['replays']==0 for r in proof)
    base=w.load_checkpoint(OUT/'smoke-base-256.pkl')
    stale=w.load_checkpoint(OUT/'smoke-stale4-256.pkl')
    assert base['state']['t']==stale['state']['t']==256
    for cp in (base,stale):
        assert cp['source_hashes']==w.source_hashes()
        assert cp['state']['life'].replay_budget['sleep_decisions']==0
        assert cp['state']['life'].replay_budget['glances']==0
    stale['state']['life'].replay_arm='replay_base'
    stale['state']['life'].replay_dose=1
    checker().compare(base['state'],stale['state'])
    assert w.torch.equal(base['torch_rng'],stale['torch_rng'])
    life=base['state']['life'];life.replay_arm=arm
    if reference:
        life.__class__=w.w13.ReplayLife
        del life.replay_dose
        base['source_hashes']=w.w13.source_hashes()
    else:
        life.replay_dose=dose
    config=list(base['config']);config[1]=arm;base['config']=tuple(config)
    with path.open('wb') as f:w.pickle.dump(base,f,protocol=5)
    common=json.loads((OUT/'smoke-base.json').read_text())
    receipt=dict(source_hashes=w.source_hashes(),wall_s=0.,arm=arm,dose=dose,end=256,
        original=False,reference=reference,prefix_replay_glances=0,
        prefix_symbols_and_bits_sha256=common['prefix_symbols_and_bits_sha256'],
        reused_sleep_free_prefix='smoke-base-256.pkl',
        reuse_proof='optimization-exact.json; cross-arm full state and RNG exact after reporting flags normalized')
    w.dump(receipt_path,receipt)
    w.dump(OUT/f'prefix-reuse-{label}.json',receipt)
    print('FORK common sleep-free prefix: '+label,flush=True)


def prefix_job(label,arm,dose=4,end=512,original=False,reference=False):
    """Save at 256 and end; hash every learned/replayed symbol and bit in order."""
    w.prior.m10._threads()
    tick=time.perf_counter(); digest=hashlib.sha256(); draws=0
    old=w.prior.TrackedLife._learn
    def observe(self,symbols,channel,prev,state=None,commit=True):
        nonlocal draws
        bits=old(self,symbols,channel,prev,state,commit)
        if self.world.t<256:
            digest.update(json.dumps([int(channel),int(prev),bool(commit)]).encode())
            digest.update(w.np.asarray(symbols).tobytes());digest.update(bits.tobytes())
            draws+=int(not commit)
        return bits
    os.environ['W12_SMOKE_PROGRESS']='1'
    cp256=OUT/f'smoke-{label}-256.pkl';cp=OUT/f'smoke-{label}.pkl'
    method=original_sleep() if original else w.ReplayLife.sleep_decision
    cached=None
    receipt_path=OUT/f'smoke-{label}.json'
    if label in ('dose1','reference') and end==512 and not cp256.exists():
        assert dose==1 and not original
        fork_sleep_free_prefix(label,arm,dose,reference,cp256,receipt_path)
    if cp256.exists() and receipt_path.exists():
        prev_receipt=json.loads(receipt_path.read_text())
        if prev_receipt['source_hashes']==w.source_hashes() and prev_receipt['arm']==arm and prev_receipt['dose']==dose and prev_receipt['original']==original and prev_receipt['reference']==reference:
            cached=prev_receipt
    with patch.object(w.prior.TrackedLife,'_learn',observe),patch.object(w.ReplayLife,'sleep_decision',method):
        run=w.w13.run_life if reference else w.run_life
        kwargs={} if reference else dict(dose=dose)
        if cached is None:run(172,arm,checkpoint=cp256,stop_at=256,**kwargs)
        if end>256:run(172,arm,checkpoint=cp,resume=cp256,stop_at=end,**kwargs)
    receipt=dict(source_hashes=w.source_hashes(),wall_s=time.perf_counter()-tick,
        arm=arm,dose=dose,end=end,original=original,reference=reference,
        prefix_symbols_and_bits_sha256=cached['prefix_symbols_and_bits_sha256'] if cached else digest.hexdigest(),
        prefix_replay_glances=cached['prefix_replay_glances'] if cached else draws)
    if cached:
        receipt['wall_s']+=cached['wall_s']
        if 'reused_sleep_free_prefix' in cached:
            receipt['reused_sleep_free_prefix']=cached['reused_sleep_free_prefix']
            receipt['reuse_proof']=cached['reuse_proof']
    w.dump(OUT/f'smoke-{label}.json',receipt)
    print('PREFIX '+label+' '+json.dumps(receipt),flush=True)

def compare_prefix(a,b,strip_dose=False):
    left,right=[w.load_checkpoint(OUT/f'smoke-{s}-256.pkl') for s in (a,b)]
    if strip_dose:
        del left['state']['life'].replay_dose
        left['state']['life'].replay_arm=right['state']['life'].replay_arm
    checker().compare(left['state'],right['state'])
    assert w.torch.equal(left['torch_rng'],right['torch_rng'])
    receipts=[json.loads((OUT/f'smoke-{s}.json').read_text()) for s in (a,b)]
    for key in ('prefix_symbols_and_bits_sha256','prefix_replay_glances'):
        assert receipts[0][key]==receipts[1][key],key
    return dict(check='optimization_exact',seed=172,decisions=256,left=a,right=b,
        symbols_bits_choices_replays_parameters_optimizer_stores_rng_traces=True,
        prefix_sha256=receipts[0]['prefix_symbols_and_bits_sha256'],replays=receipts[0]['prefix_replay_glances'])
