"""W13b: replay dose; compression principles 2 and 4. W13 life unchanged.

Each sleep decision draws with replacement from the fixed W13 distribution.
Each draw uses W13's zero-state learning in order. Only the final exam-store
rescore is retained: intermediate scores have no readers between replay updates.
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
    if os.environ.get('_W13B_MAIN') != '1':
        os.environ['_W13B_MAIN'] = '1'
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
import w13_stale_replay as w13
prior = w13.prior
BASE_SLEEP = prior.TrackedLife.sleep_decision
ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(172,180))
CORTICES = ('replay_base','replay_stale4')
L_SCORE = 4096
DATASET = 'ezzzzzx/pdp-code-w13b'
CODE_FILES = ('w13b_dose.py',) + w13.CODE_FILES
dump = w13.dump
source_hashes = lambda: {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CODE_FILES}
DepartureWorld = w13.DepartureWorld
replay_distribution = w13.replay_distribution

class ReplayLife(w13.ReplayLife):
    dose_setting = 4
    replay_arm = 'replay_base'
    force_zero_setting = False
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.replay_dose = 1 if self.replay_arm == 'replay_base' else type(self).dose_setting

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
            learned = False
            # Intermediate rescoring writes only bit_by_id/cached_sum/score_s.
            # No draw, learning step or controller reads these until we return.
            # Keep the final rescore with precisely the inherited batch/order.
            with patch.object(self,'_rescore',lambda: None):
                for _ in range(self.replay_dose-1):
                    learned = BASE_SLEEP(self) or learned
            learned = BASE_SLEEP(self) or learned
        b = self.replay_budget
        b['sleep_decisions'] += 1
        b['nonempty'] += int(bool(pool))
        b['glances'] += len(selected)
        b['symbols'] += sum(len(g.symbols) for g in selected)
        assert len(selected) == self.replay_dose * int(bool(pool))
        assert int(learned) == int(bool(pool))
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


def run_life(seed,cortex='replay_base',force_zero=False,dose=4,**kwargs):
    assert cortex in CORTICES
    with patch.object(prior,'TrackedLife',ReplayLife), \
         patch.object(prior,'DayNightWorld',DepartureWorld), \
         patch.object(prior,'source_hashes',source_hashes), \
         patch.object(prior,'CORTICES',CORTICES), \
         patch.object(ReplayLife,'replay_arm',cortex), \
         patch.object(ReplayLife,'force_zero_setting',force_zero), \
         patch.object(ReplayLife,'dose_setting',dose):
        # Calling prior.run_life retains its deep_norm normalization and hooks.
        row = prior.run_life(seed,cortex,**kwargs)
    return row


def load_checkpoint(path):
    return prior.load_checkpoint(path)


def kernel_main(seed,cortex,part,parts,kernel_id,out='/kaggle/working'):
    assert seed in SEEDS and cortex in CORTICES and 1<=part<=parts<=64
    assert kernel_id==f'ezzzzzx/w13b-{cortex.replace("_","-")}-s{seed}-p{part}'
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
    seeds = tuple(payload['estimate']['seeds'])
    assert seeds in (SEEDS,SEEDS[:6])
    count = len(seeds) * sum(payload['estimate']['parts'].values())
    if count > 300:
        raise RuntimeError(f'{count} parts exceeds 300; stopping before staging')
    base = ROOT / 'kaggle/w13b'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w13b', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    old_manifest = json.loads((base/'manifest.json').read_text()) if (base/'manifest.json').exists() else []
    manifest = []
    dump(base / 'plan.json',dict(seeds=seeds,required_count=6 if len(seeds)==8 else 5,
        parts=payload['estimate']['parts'],total_parts=count,
        amendment='orchestrator 7 Dec profile first; six seeds only if eight exceed 300'))
    for seed in seeds:
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w13b-{cortex.replace("_", "-")}-s{seed}' + f'-p{part}'
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w13b-')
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
    hits = list(Path('/kaggle/input').rglob('w13b_dose.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w13b_dose as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)

def timing():
    """W13 bound, pricing sequential learning and one final full-store rescore."""
    prior.m10._threads()
    with patch.object(prior.w,'GeoMixer',prior.norm.NormalizedMixer):obj=prior.BASE_DEEP()
    tok=np.arange(64)%len(prior.m7.ALPHA)
    tick=time.perf_counter();obj.learn_glance(tok,0,-1);learn=time.perf_counter()-tick
    def rate(batch,length,one_room=False):
        x=torch.arange(batch*length).reshape(batch,length)%len(prior.m7.ALPHA)
        tick=time.perf_counter()
        obj.score_sequences(x,torch.full((batch,),-1),torch.zeros(batch,dtype=torch.long) if one_room else torch.arange(batch)%19)
        return time.perf_counter()-tick
    times=dict(learn_s=learn,one_s=rate(1,64),room_s=rate(prior.m7.R,64,True),
        full_store_s=rate(18*prior.m7.R,64),checkpoint_s=rate(18,2048),visit_exam_s=rate(1,256))
    dump(ROOT/'results/w13b/operation-timing.json',times)
    result = dict(parts={}, segment_wall_s={}, timing={}, limit_s=3600, margin=1.5, startup_s=30)
    for arm,dose in [('replay_base',1),('replay_stale4',4)]:
        per = max(times['learn_s'] + 3*times['room_s'] + times['one_s'],
                  dose*times['learn_s']+times['full_store_s']) + times['full_store_s']/128
        for parts in range(1,4097):
            size = math.ceil(4096/parts)
            cp = min(8,math.ceil(size/512)+1)
            probes = 4*math.ceil(size/8)+2*math.ceil(size/128)+10
            bound = 30+1.5*(size*per+probes*times['visit_exam_s']+cp*times['checkpoint_s'])
            if bound <= 3600: break
        assert bound <= 3600
        result['parts'][arm] = parts
        result['segment_wall_s'][arm] = bound
        result['timing'][arm] = dict(times,per_decision_s=per,part_extra_exam_bound=probes,dose=dose)
    result['eight_seed_total_parts'] = len(SEEDS)*sum(result['parts'].values())
    result['seeds'] = list(SEEDS if result['eight_seed_total_parts']<=300 else SEEDS[:6])
    result['required_count'] = 6 if len(result['seeds'])==8 else 5
    result['total_parts'] = len(result['seeds'])*sum(result['parts'].values())
    return result


def smoke_job(label,arm,dose=4,stop_at=512,resume=None):
    prior.m10._threads()
    out=ROOT/'results/w13b'
    path=out/f'smoke-{label}.pkl'
    start=time.perf_counter()
    os.environ['W12_SMOKE_PROGRESS']='1'
    if arm.startswith('w13_'):
        w13.run_life(172,arm.removeprefix('w13_'),checkpoint=path,stop_at=stop_at)
    else:
        run_life(172,arm,dose=dose,checkpoint=path,stop_at=stop_at,resume=resume)
    dump(out/f'smoke-{label}.json',dict(source_hashes=source_hashes(),wall_s=time.perf_counter()-start,
         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arm=arm,dose=dose,stop_at=stop_at))


def smoke():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import importlib.util
    out=ROOT/'results/w13b';out.mkdir(parents=True,exist_ok=True)
    estimate=timing()
    dump(out/'timing.json',estimate)
    print('TIMING '+json.dumps(estimate),flush=True)
    payload=dict(ok=False,source_hashes=source_hashes(),estimate=estimate,checks=[])
    if estimate['total_parts']>300:
        payload['stopped']='total parts exceeds 300; not staged; life smoke not run'
        dump(out/'smoke.json',payload)
        raise RuntimeError(f"{estimate['total_parts']} parts exceeds 300; stopping before staging")
    spec=importlib.util.spec_from_file_location('check_w13b',ROOT/'kaggle/w13/check_state.py')
    check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
    sys.path.insert(0,str(ROOT/'kaggle/w13b'))
    import profile_audit as audit
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(audit.prefix_job,*a) for a in [
            ('base-reference','replay_base',1,256,False,True),
            ('base','replay_base',1,256),
            ('original-stale4','replay_stale4',4,256,True),
            ('stale4','replay_stale4',4,256)]]
        for job in jobs:job.result()
    payload['checks'].append(audit.compare_prefix('base','base-reference',True))
    payload['checks'].append(audit.compare_prefix('stale4','original-stale4'))
    dump(out/'optimization-exact.json',payload['checks'])
    print('EXACT first 256 decisions: bits, choices, replays and full state',flush=True)
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(audit.prefix_job,*a) for a in [
            ('base-reference','replay_base',1,512,False,True),
            ('base','replay_base',1,512),
            ('stale4','replay_stale4',4,512),
            ('reference','replay_stale',1,512,False,True),
            ('dose1','replay_stale4',1,512)]]
        for job in jobs:job.result()
    for label,ref in [('dose1','reference'),('base','base-reference')]:
        a,b=[load_checkpoint(out/f'smoke-{n}.pkl') for n in (label,ref)]
        delattr(a['state']['life'],'replay_dose')
        a['state']['life'].replay_arm=b['state']['life'].replay_arm
        check.compare(a['state'],b['state'])
        assert torch.equal(a['torch_rng'],b['torch_rng'])
        payload['checks'].append(dict(check='W13_exact',prefix=label,seed=172,decisions=512))
    for label,arm,dose in [('base','replay_base',1),('stale4','replay_stale4',4)]:
        cp=load_checkpoint(out/f'smoke-{label}.pkl')
        budget=cp['state']['life'].replay_budget
        assert budget['glances']==dose*budget['nonempty']==dose*budget['sleep_decisions']
        assert budget['symbols']==64*budget['glances']
        payload['checks'].append(dict(check='dose',arm=arm,dose=dose,budget=budget))
        initial=out/f'smoke-{label}.pkl'
        smoke_job(label+'-direct',arm,dose,544,initial)
        smoke_job(label+'-mid',arm,dose,531,initial)
        smoke_job(label+'-resumed',arm,dose,544,out/f'smoke-{label}-mid.pkl')
        a,b=[load_checkpoint(out/f'smoke-{label}-{n}.pkl') for n in ('direct','resumed')]
        check.compare(a['state'],b['state']);assert torch.equal(a['torch_rng'],b['torch_rng'])
        payload['checks'].append(check.probe_hook(a['state']['life'],b['state']['life'],544))
        payload['checks'].append(dict(check='exact_resume',arm=arm,start=512,split=531,end=544))
    payload['first_three_sleeps']={label:load_checkpoint(out/f'smoke-{label}.pkl')['state']['life'].replay_audit for label in ('base','stale4')}
    payload['audit_sha256']=hashlib.sha256((ROOT/'kaggle/w13b/profile_audit.py').read_bytes()).hexdigest()
    payload['ok']=True
    dump(out/'smoke.json',payload)
    return payload


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--timing',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--stage',action='store_true')
    args=parser.parse_args()
    if args.timing:
        result=timing()
        dump(ROOT/'results/w13b/timing.json',result)
        print(json.dumps(result),flush=True)
        return
    payload=smoke() if args.smoke else json.loads((ROOT/'results/w13b/smoke.json').read_text())
    if args.stage:stage(payload)


if __name__=='__main__':
    import w13b_dose
    w13b_dose.main()
