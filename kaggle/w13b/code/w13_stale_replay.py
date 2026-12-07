"""W13: staleness-weighted sleep replay; compression principles 2 and 4.

The W12 deep_norm loop, probes, store, controller and learning rule are imported.
Only replay selection changes. A departure completes at boundary t+1; at the
start of decision u its age is u-(t+1). Current room/corridor have age zero.
Birth does not clear departure clocks or stored glances.
"""
import os
import sys
sys.dont_write_bytecode = True
if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CURIO_LR'] = '0.004'
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if os.environ.get('_W13_MAIN') != '1':
        os.environ['_W13_MAIN'] = '1'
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
import w12_room_keyed as prior

ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(164,172))
CORTICES = ('replay_base','replay_stale')
L_SCORE = 4096
DATASET = 'ezzzzzx/pdp-code-w13'
CODE_FILES = ('w13_stale_replay.py',) + prior.CODE_FILES
dump = prior.dump


def source_hashes():
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CODE_FILES}


class DepartureWorld(prior.DayNightWorld):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.last_left = [None]*18

    def step(self,action,rng):
        before = self.room
        result = super().step(action,rng)
        if self.room != before:
            self.last_left[before] = self.t+1
        return result

    def staleness(self,slot):
        left = self.last_left[slot] if slot < 18 else None
        return 0 if slot == self.room or left is None else self.t-left


def replay_distribution(life, pool):
    slots = [life.world.rooms.index(life.names[g.channel]) if g.channel != life.corridor else 18
             for g in pool]
    ages = [0 if life.force_zero else life.world.staleness(c) for c in slots]
    weights = 1.+np.asarray(ages,dtype=np.float64)
    assert (weights >= 1).all()
    return slots, ages, weights/weights.sum()


class ReplayLife(prior.TrackedLife):
    replay_arm = 'replay_base'
    force_zero_setting = False
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.replay_arm = type(self).replay_arm
        self.force_zero = type(self).force_zero_setting
        self.replay_budget = dict(sleep_decisions=0,nonempty=0,glances=0,symbols=0)
        # Only first three sleep decisions; per-room aggregates, never glance arrays.
        self.replay_audit = []

    def sleep_decision(self):
        pool = self.replay.flat()
        slots, ages, probabilities = replay_distribution(self,pool) if pool else ([],[],[])
        selected = []
        original = self.replay.draw
        def draw(rng):
            assert rng is self.sleep_rng
            # Uniform fallback preserves baseline integer sampling and RNG state
            # exactly when all stalenesses are zero (also on an empty store).
            if self.replay_arm == 'replay_base' or not any(ages):
                glance = original(rng)
            else:
                glance = pool[int(rng.choice(len(pool),p=probabilities))]
            if glance is not None:selected.append(glance)
            return glance
        with patch.object(self.replay,'draw',draw):
            learned = super().sleep_decision()
        b = self.replay_budget
        b['sleep_decisions'] += 1
        b['nonempty'] += int(bool(pool))
        b['glances'] += len(selected)
        b['symbols'] += sum(len(g.symbols) for g in selected)
        assert len(selected) == int(bool(pool)) == int(learned)
        if len(self.replay_audit)<3:
            rows=[]
            for slot in sorted(set(slots)):
                ids=[i for i,c in enumerate(slots) if c==slot]
                count=sum(g.channel==pool[ids[0]].channel for g in selected)
                rows.append(dict(slot=slot,staleness=ages[ids[0]],stored=len(ids),
                    uniform_share=len(ids)/len(pool),weighted_share=float(sum(probabilities[i] for i in ids)),
                    selected=count,realized_share=count/len(selected) if selected else None))
            self.replay_audit.append(dict(t=self.world.t,glances=len(selected),rooms=rows))
        return learned


def run_life(seed,cortex='replay_base',force_zero=False,**kwargs):
    assert cortex in CORTICES
    with patch.object(prior,'TrackedLife',ReplayLife), \
         patch.object(prior,'DayNightWorld',DepartureWorld), \
         patch.object(prior,'source_hashes',source_hashes), \
         patch.object(prior,'CORTICES',CORTICES), \
         patch.object(ReplayLife,'replay_arm',cortex), \
         patch.object(ReplayLife,'force_zero_setting',force_zero):
        # Calling prior.run_life retains its deep_norm normalization and hooks.
        row = prior.run_life(seed,cortex,**kwargs)
    return row


def load_checkpoint(path):
    return prior.load_checkpoint(path)


def kernel_main(seed,cortex,part,parts,kernel_id,out='/kaggle/working'):
    assert seed in SEEDS and cortex in CORTICES and 1<=part<=parts<=64
    assert kernel_id==f'ezzzzzx/w13-{cortex.replace("_","-")}-s{seed}-p{part}'
    out=Path(out);name=f'{cortex}-s{seed}';resume=None
    if part>1:
        hits=list(Path('/kaggle/input').rglob(f'{name}-p{part-1}.pkl'))
        assert len(hits)==1,'expected unique previous checkpoint'
        resume=hits[0]
    end=L_SCORE*part//parts
    # Save final state too, so audits can inspect all clocks and RNGs.
    cp=out/f'{name}-p{part}.pkl'
    start=time.perf_counter()
    row=run_life(seed,cortex,checkpoint=cp,resume=resume,stop_at=end)
    if row['complete']:
        life=load_checkpoint(cp)['state']['life']
        row['replay_budget']=life.replay_budget
        row['replay_audit']=life.replay_audit
    payload=dict(seed=seed,cortex=cortex,kernel_id=kernel_id,part=part,parts=parts,workers=1,
        runs=[row],code_sha256=source_hashes(),wall_s=time.perf_counter()-start,
        checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),checkpoint_file=cp.name)
    dump(out/f'{name}-p{part}.json',payload)
    print(json.dumps(dict(seed=seed,cortex=cortex,part=part,decision=end,wall_s=payload['wall_s'])),flush=True)


def stage(payload):
    assert payload['ok'] and payload['source_hashes'] == source_hashes()
    base = ROOT / 'kaggle/w13'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w13', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    old_manifest = json.loads((base/'manifest.json').read_text()) if (base/'manifest.json').exists() else []
    manifest = []
    for seed in SEEDS:
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w13-{cortex.replace("_", "-")}-s{seed}' + f'-p{part}'
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w13-')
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
    hits = list(Path('/kaggle/input').rglob('w13_stale_replay.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w13_stale_replay as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)


def smoke_job(label,arm,force_zero=False,stop_at=512,resume=None):
    prior.m10._threads()
    out=ROOT/'results/w13';out.mkdir(parents=True,exist_ok=True)
    path=out/f'smoke-{label}.pkl';receipt=out/f'smoke-{label}.json'
    config=dict(arm=arm,force_zero=force_zero,stop_at=stop_at,resume=str(resume) if resume else None)
    if path.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['source_hashes']==source_hashes() and r['config']==config and r['sha256']==hashlib.sha256(path.read_bytes()).hexdigest():
            print('SMOKE cached '+label,flush=True);return
    start=time.perf_counter()
    os.environ['W12_SMOKE_PROGRESS']='1'
    if arm=='w12_reference':
        prior.run_life(164,'deep_norm',checkpoint=path,stop_at=stop_at)
    else:
        run_life(164,arm,force_zero=force_zero,checkpoint=path,stop_at=stop_at,resume=resume)
    dump(receipt,dict(config=config,source_hashes=source_hashes(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-start))
    print(f'SMOKE finished {label} in {time.perf_counter()-start:.3f}s',flush=True)


def timing():
    prior.m10._threads()
    with patch.object(prior.w,'GeoMixer',prior.norm.NormalizedMixer):obj=prior.BASE_DEEP()
    tok=np.arange(64)%len(prior.m7.ALPHA)
    tick=time.perf_counter();obj.learn_glance(tok,0,-1);learn=time.perf_counter()-tick
    def rate(batch,length,one_room=False):
        x=torch.arange(batch*length).reshape(batch,length)%len(prior.m7.ALPHA)
        tick=time.perf_counter()
        obj.score_sequences(x,torch.full((batch,),-1),torch.zeros(batch,dtype=torch.long) if one_room else torch.arange(batch)%19)
        return time.perf_counter()-tick
    one,room,store,exam,visit=rate(1,64),rate(prior.m7.R,64,True),rate(18*prior.m7.R,64),rate(18,2048),rate(1,256)
    # Full-store rescore dominates replay; wake room progress + insertion/snapshot
    # has at most three room scores and one singleton score. Retain W12's
    # conservative birth rescore allowance and visit-closure probe bound.
    per=learn+max(3*room+one,store)+store/128
    for parts in range(1,65):
        size=math.ceil(4096/parts)
        cp=min(8,math.ceil(size/512)+1)
        probes=4*math.ceil(size/8)+2*math.ceil(size/128)+10
        bound=30+1.5*(size*per+probes*visit+cp*exam)
        if bound<=3600:break
    assert bound<=3600
    times=dict(learn_s=learn,one_s=one,room_s=room,full_store_s=store,checkpoint_s=exam,
               visit_exam_s=visit,per_decision_s=per,part_extra_exam_bound=probes)
    return dict(parts={a:parts for a in CORTICES},segment_wall_s={a:bound for a in CORTICES},
        timing={a:times for a in CORTICES},limit_s=3600,margin=1.5,startup_s=30)


def smoke():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import importlib.util
    spec=importlib.util.spec_from_file_location('w13_check',ROOT/'kaggle/w13/check_state.py')
    check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
    out=ROOT/'results/w13';out.mkdir(parents=True,exist_ok=True)
    payload=dict(ok=False,source_hashes=source_hashes(),checks=[],L=4096)
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(smoke_job,*args) for args in [
            ('base','replay_base',False),('zero','replay_stale',True),
            ('stale','replay_stale',False),('reference','w12_reference',False)]]
        for j in jobs:j.result()
    a,b=[load_checkpoint(out/f'smoke-{n}.pkl') for n in ('base','zero')]
    # Only the treatment flag and the reporting arm may differ at all-zero ages.
    b['state']['life'].replay_arm=a['state']['life'].replay_arm
    b['state']['life'].force_zero=a['state']['life'].force_zero
    b['state']['life'].replay_audit=a['state']['life'].replay_audit
    check.compare(a['state'],b['state']);assert torch.equal(a['torch_rng'],b['torch_rng'])
    payload['checks'].append(dict(check='zero_staleness_exact',seed=164,decisions=512,all_parameters_optimizer_stores_rng_traces=True))
    reference=load_checkpoint(out/'smoke-reference.pkl')
    # Extra W13 reporting fields/clocks have no effect on the W12 baseline.
    aa=pickle.loads(pickle.dumps(a['state'],protocol=5));rr=reference['state']
    for k in ('replay_arm','force_zero','replay_budget','replay_audit'):delattr(aa['life'],k)
    del aa['world'].last_left
    check.compare(aa,rr);assert torch.equal(a['torch_rng'],reference['torch_rng'])
    payload['checks'].append(dict(check='W12_baseline_exact',seed=164,decisions=512))
    stale=load_checkpoint(out/'smoke-stale.pkl')
    for name,cp in [('base',a),('stale',stale)]:
        life=cp['state']['life'];budget=life.replay_budget
        assert budget['glances']==budget['nonempty']==budget['sleep_decisions']
        assert budget['symbols']==64*budget['glances']
        for r in life.replay_audit:print('REPLAY '+name+' '+json.dumps(r),flush=True)
    payload['checks'].append(dict(check='same_budget_rule',glances_per_nonempty_sleep=1,symbols_per_glance=64,
        base=a['state']['life'].replay_budget,stale=stale['state']['life'].replay_budget))
    # Direct and split continuations include old-room probes and pending buffers.
    for arm,label in [('replay_base','base'),('replay_stale','stale')]:
        initial=out/f'smoke-{label}.pkl'
        smoke_job(label+'-direct',arm,False,544,initial)
        smoke_job(label+'-mid',arm,False,531,initial)
        smoke_job(label+'-resumed',arm,False,544,out/f'smoke-{label}-mid.pkl')
        left,right=[load_checkpoint(out/f'smoke-{label}-{n}.pkl') for n in ('direct','resumed')]
        check.compare(left['state'],right['state']);assert torch.equal(left['torch_rng'],right['torch_rng'])
        hook=check.probe_hook(left['state']['life'],right['state']['life'],544)
        payload['checks'].append(hook)
        payload['checks'].append(dict(check='exact_resume',arm=arm,start=512,split=531,end=544,
            pending_exam_buffers=len(left['state']['life'].pending_exams),
            actual_visit_rows=len(left['state']['life'].visit_rows),departure_clocks=True))
    payload['first_three_sleeps']={a:load_checkpoint(out/f'smoke-{label}.pkl')['state']['life'].replay_audit
        for a,label in [('replay_base','base'),('replay_stale','stale')]}
    payload['estimate']=timing()
    payload['ok']=True
    dump(out/'smoke.json',payload)
    return payload


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stage',action='store_true')
    args=parser.parse_args()
    payload=smoke() if args.smoke else json.loads((ROOT/'results/w13/smoke.json').read_text())
    if args.stage:stage(payload)


if __name__=='__main__':
    import w13_stale_replay
    w13_stale_replay.main()
