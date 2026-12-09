"""W14 local metaplasticity: improve the compressor (principle 2) and its actions (4).

Only applied optimizer displacements change. Own losses, clipped trace gradients,
Adam moments, See detachment, replay dose, rates and the W12 life are inherited.
Importance uses the clipped gradient presented to Adam and the actual displacement.
Mixer proposal includes its inherited nonnegative projection; scaling its feasible
 displacement keeps it nonnegative. The old importance determines this step's scale.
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
    if os.environ.get('_W14_MAIN') != '1':
        os.environ['_W14_MAIN'] = '1'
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
import w13_stale_replay as replay
prior = replay.prior
ROOT = Path(__file__).resolve().parent
CORTICES = ('meta_base','meta_si')
L_SCORE = 4096
DATASET = 'ezzzzzx/pdp-code-w14'
CODE_FILES = ('w14_metaplastic.py',) + replay.CODE_FILES
dump = prior.dump


def source_hashes():
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CODE_FILES}


def importance_scale(omega):
    # This is the only reduction: within this one parameter tensor. Exact 1 at zero.
    mean = omega.mean()
    return torch.ones_like(omega) if mean == 0 else 1 / (1 + omega / mean)


class MetaStep:
    force_one = False

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None, 'W14 own gradients are computed before optimizer.step'
        params = [p for group in self.param_groups for p in group['params'] if p.grad is not None]
        before = [p.detach().clone() for p in params]
        # Keep importance separate from Adam's lazily initialized state. This also
        # avoids disturbing Adam's empty-state initialization on its first step.
        if getattr(self,'omega',None) is None:
            self.omega = [torch.zeros_like(p) for group in self.param_groups for p in group['params']]
        all_params = [p for group in self.param_groups for p in group['params']]
        history = {id(p):o for p,o in zip(all_params,self.omega)}
        result = super().step()
        for p,old in zip(params,before):
            omega = history[id(p)]
            scale = importance_scale(omega)
            if not self.force_one and torch.any(omega != 0):
                p.copy_(old + scale * (p-old))
            # Applied delta includes float32 rounding and any inherited projection.
            omega.add_((p.grad * (p-old)).abs())
            assert torch.isfinite(omega).all()
        return result

    def __getstate__(self):
        state = super().__getstate__()
        state['w14_omega'] = getattr(self,'omega',None)
        state['w14_force_one'] = self.force_one
        return state

    def __setstate__(self, state):
        state = dict(state)
        if 'w14_omega' in state:
            self.omega = state.pop('w14_omega')
            self.force_one = state.pop('w14_force_one')
        super().__setstate__(state)

    def state_dict(self):
        state = super().state_dict()
        state['w14_omega'] = getattr(self,'omega',None)
        state['w14_force_one'] = self.force_one
        return state

    def load_state_dict(self, state):
        state = dict(state)
        self.omega = state.pop('w14_omega')
        self.force_one = state.pop('w14_force_one')
        return super().load_state_dict(state)


class MetaAdam(MetaStep, torch.optim.Adam):
    pass


class MetaNonnegativeAdam(MetaStep, prior.norm.NonnegativeAdam):
    pass


class MetaCortex(prior.BASE_DEEP):
    force_one_setting = False
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for bank in self.layers:
            bank.opt = MetaAdam(bank.params,**bank.opt.defaults)
            bank.opt.force_one = self.force_one_setting
        old = self.mixer.opt
        self.mixer.opt = MetaNonnegativeAdam([self.mixer.raw],**old.defaults)
        self.mixer.opt.force_one = self.force_one_setting


def scale_stats(cortex):
    rows=[]
    for label,opt in [(f'layer_{k+1}',b.opt) for k,b in enumerate(cortex.layers)] + [('mixer',cortex.mixer.opt)]:
        params=[p for g in opt.param_groups for p in g['params']]
        omega=getattr(opt,'omega',[torch.zeros_like(p) for p in params])
        scales=torch.cat([importance_scale(o).flatten() for o in omega])
        rows.append(dict(layer=label,min=float(scales.min()),median=float(scales.median()),max=float(scales.max()),
            parameters=scales.numel(),tensor_medians=[float(importance_scale(o).median()) for o in omega]))
    return rows


def run_life(seed,cortex='meta_base',force_one=False,**kwargs):
    assert cortex in CORTICES
    deep = MetaCortex if cortex == 'meta_si' else prior.w.DeepCortex
    with patch.object(prior,'TrackedLife',replay.ReplayLife), \
         patch.object(prior,'DayNightWorld',replay.DepartureWorld), \
         patch.object(prior,'source_hashes',source_hashes), \
         patch.object(prior,'CORTICES',CORTICES), \
         patch.object(prior,'BASE_DEEP',deep), \
         patch.object(replay.ReplayLife,'replay_arm','replay_base'), \
         patch.object(MetaCortex,'force_one_setting',force_one):
        return prior.run_life(seed,cortex,**kwargs)


def load_checkpoint(path):
    return prior.load_checkpoint(path)


def selected_seeds(estimate):
    return tuple(range(180,186 if 8*sum(estimate['parts'].values())>250 else 188))


def smoke_job(label,arm,force_one=False,stop_at=512,resume=None):
    prior.m10._threads()
    out=ROOT/'results/w14'
    cp=out/f'smoke-{label}.pkl'; receipt=out/f'smoke-{label}.json'
    config=dict(arm=arm,force_one=force_one,stop_at=stop_at,resume=str(resume) if resume else None)
    if cp.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['config']==config and r['source_hashes']==source_hashes() and r['sha256']==hashlib.sha256(cp.read_bytes()).hexdigest():
            print('SMOKE cached '+label,flush=True);return
    start=time.perf_counter()
    os.environ['W12_SMOKE_PROGRESS']='1'
    run_life(180,arm,force_one=force_one,stop_at=stop_at,resume=resume,checkpoint=cp)
    dump(receipt,dict(config=config,source_hashes=source_hashes(),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),wall_s=time.perf_counter()-start))
    print('SMOKE '+label+' '+str(time.perf_counter()-start),flush=True)


def timing():
    prior.m10._threads()
    parts_by={};bounds={};times={}
    for arm in CORTICES:
        with patch.object(prior.w,'GeoMixer',prior.norm.NormalizedMixer):
            obj=(MetaCortex if arm=='meta_si' else prior.w.DeepCortex)()
        tok=np.arange(64)%len(prior.m7.ALPHA)
        # Warm then measure repeated operations, using the slowest measurement.
        obj.learn_glance(tok,0,-1)
        def measure(fn):
            values=[]
            for _ in range(3):
                start=time.perf_counter();fn();values.append(time.perf_counter()-start)
            return max(values)
        learn=measure(lambda:obj.learn_glance(tok,0,-1))
        def rate(batch,length,one_room=False):
            x=torch.arange(batch*length).reshape(batch,length)%len(prior.m7.ALPHA)
            return measure(lambda:obj.score_sequences(x,torch.full((batch,),-1),torch.zeros(batch,dtype=torch.long) if one_room else torch.arange(batch)%19))
        one,room,store,exam,visit=rate(1,64),rate(prior.m7.R,64,True),rate(18*prior.m7.R,64),rate(18,2048),rate(1,256)
        per=learn+max(3*room+one,store)+store/128
        for parts in range(1,65):
            size=math.ceil(4096/parts);cp=min(8,math.ceil(size/512)+1)
            probes=4*math.ceil(size/8)+2*math.ceil(size/128)+10
            bound=30+1.5*(size*per+probes*visit+cp*exam)
            if bound<=3600:break
        assert bound<=3600
        parts_by[arm]=parts;bounds[arm]=bound
        times[arm]=dict(learn_s=learn,one_s=one,room_s=room,full_store_s=store,checkpoint_s=exam,visit_exam_s=visit,per_decision_s=per,part_extra_exam_bound=probes)
    estimate=dict(parts=parts_by,segment_wall_s=bounds,timing=times,limit_s=3600,margin=1.5,startup_s=30)
    estimate['seeds']=selected_seeds(estimate)
    estimate['total_parts']=len(estimate['seeds'])*sum(parts_by.values())
    estimate['required_count']=6 if len(estimate['seeds'])==8 else 5
    return estimate


def smoke():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import importlib.util
    spec=importlib.util.spec_from_file_location('check_w14',ROOT/'kaggle/w14/check_state.py')
    check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
    out=ROOT/'results/w14';out.mkdir(parents=True,exist_ok=True)
    estimate=timing();dump(out/'timing.json',estimate)
    print('TIMING '+json.dumps(estimate),flush=True)
    payload=dict(ok=False,source_hashes=source_hashes(),estimate=estimate,checks=[])
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        for job in [pool.submit(smoke_job,*a) for a in [('base','meta_base'),('one','meta_si',True),('si','meta_si')]]:
            job.result()
    a,b=[load_checkpoint(out/f'smoke-{n}.pkl') for n in ('base','one')]
    # Strip just treatment-only optimizer metadata; all Adam state must still match.
    bc=b['state']['life'].cortex
    for opt in [bank.opt for bank in bc.layers]+[bc.mixer.opt]:
        del opt.omega
        opt.__class__=prior.norm.NonnegativeAdam if opt is bc.mixer.opt else torch.optim.Adam
        del opt.force_one
    check.compare(a['state'],b['state']);assert torch.equal(a['torch_rng'],b['torch_rng'])
    payload['checks'].append(dict(check='forced_one_exact',seed=180,decisions=512,parameters_optimizer_rng_traces_stores_choices_bits=True))
    si=load_checkpoint(out/'smoke-si.pkl')
    stats=scale_stats(si['state']['life'].cortex)
    for row in stats:
        print('SCALE '+json.dumps(row),flush=True)
        assert 0<row['min']<=row['median']<=row['max']<=1 and row['median']>=.3
    payload['scales_512']=stats
    payload['checks'].append(dict(check='locality',formula='omega_i += abs(clipped_g_i * applied_delta_i); scale from previous omega_i and same-tensor mean only',cross_tensor_terms=False))
    for arm,label in [('meta_base','base'),('meta_si','si')]:
        initial=out/f'smoke-{label}.pkl'
        smoke_job(label+'-direct',arm,False,544,initial)
        smoke_job(label+'-mid',arm,False,531,initial)
        smoke_job(label+'-resumed',arm,False,544,out/f'smoke-{label}-mid.pkl')
        left,right=[load_checkpoint(out/f'smoke-{label}-{n}.pkl') for n in ('direct','resumed')]
        check.compare(left['state'],right['state']);assert torch.equal(left['torch_rng'],right['torch_rng'])
        payload['checks'].append(check.probe_hook(left['state']['life'],right['state']['life'],544))
        payload['checks'].append(dict(check='exact_resume',arm=arm,start=512,split=531,end=544,importance=True))
    payload['ok']=True;dump(out/'smoke.json',payload)
    return payload


def kernel_main(seed,cortex,part,parts,kernel_id,out='/kaggle/working'):
    assert 180 <= seed <= 187 and cortex in CORTICES and 1<=part<=parts<=64
    assert kernel_id==f'ezzzzzx/w14-{cortex.replace("_","-")}-s{seed}-p{part}'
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
        row['scale_stats']=scale_stats(life.cortex)
        row['replay_budget']=life.replay_budget
        row['replay_audit']=life.replay_audit
    payload=dict(seed=seed,cortex=cortex,kernel_id=kernel_id,part=part,parts=parts,workers=1,
        runs=[row],code_sha256=source_hashes(),wall_s=time.perf_counter()-start,
        checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),checkpoint_file=cp.name)
    dump(out/f'{name}-p{part}.json',payload)
    print(json.dumps(dict(seed=seed,cortex=cortex,part=part,decision=end,wall_s=payload['wall_s'])),flush=True)


def stage(payload):
    assert payload['ok'] and payload['source_hashes'] == source_hashes()
    base = ROOT / 'kaggle/w14'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w14', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    old_manifest = json.loads((base/'manifest.json').read_text()) if (base/'manifest.json').exists() else []
    manifest = []
    for seed in selected_seeds(payload['estimate']):
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w14-{cortex.replace("_", "-")}-s{seed}' + f'-p{part}'
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w14-')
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
    hits = list(Path('/kaggle/input').rglob('w14_metaplastic.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w14_metaplastic as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stage',action='store_true')
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    if args.timing:
        print(json.dumps(timing()),flush=True);return
    payload=smoke() if args.smoke else json.loads((ROOT/'results/w14/smoke.json').read_text())
    if args.stage:
        stage(payload)
        dump(ROOT/'kaggle/w14/plan.json',payload['estimate'])

if __name__=='__main__':
    import w14_metaplastic
    w14_metaplastic.main()
