"""W14b: consolidate recurrent features; keep readouts and mixer plastic.
Serves compression principles 2 (improve the compressor) and 4 (its actions).
W14 life, local SI rule and Adam state semantics are inherited without retuning.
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
    if os.environ.get('_W14B_MAIN') != '1':
        os.environ['_W14B_MAIN'] = '1'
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
import w14_metaplastic as w14
replay = w14.replay
prior = w14.prior
ROOT = Path(__file__).resolve().parent
CORTICES = ('meta_base', 'si_features')
SEEDS = tuple(range(186, 192))
L_SCORE = w14.L_SCORE
DATASET = 'ezzzzzx/pdp-code-w14b'
CODE_FILES = ('w14b_si_features.py',) + w14.CODE_FILES
dump = w14.dump
importance_scale = w14.importance_scale
FEATURE_NAMES = ('nu', 'theta', 'B_re', 'B_im', 'embedding.weight', 'channel_emb')
READOUT_NAMES = ('W.weight', 'P1.weight', 'P2.weight', 'V.weight')


def source_hashes():
    return {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CODE_FILES}


def parameter_split(bank):
    named = list(bank.model.named_parameters()) + [('channel_emb', bank.channel_emb)]
    assert {n for n,p in named} == set(FEATURE_NAMES + READOUT_NAMES)
    assert [id(p) for n,p in named] == [id(p) for p in bank.params]
    return named


class FeatureAdam(w14.MetaAdam):
    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        all_params = [p for g in self.param_groups for p in g['params']]
        mask = self.param_groups[0]['si_mask']
        assert len(mask) == len(all_params)
        if getattr(self, 'omega', None) is None:
            self.omega = [torch.zeros_like(p) for p in all_params]
        selected = [(p,o,p.detach().clone()) for p,o,m in zip(all_params,self.omega,mask)
                    if m and p.grad is not None]
        # The inherited Adam proposal, moments, clocks, order and clipping remain intact.
        result = torch.optim.Adam.step(self)
        for p,omega,old in selected:
            scale = importance_scale(omega)
            if not self.force_one and torch.any(omega != 0):
                p.copy_(old + scale * (p-old))
            omega.add_((p.grad * (p-old)).abs())
            assert torch.isfinite(omega).all()
        return result


class FeatureCortex(prior.BASE_DEEP):
    force_one_setting = False
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k,bank in enumerate(self.layers):
            names = [n for n,p in parameter_split(bank)]
            bank.opt = FeatureAdam(bank.params, **bank.opt.defaults)
            bank.opt.param_groups[0]['si_mask'] = tuple(n in FEATURE_NAMES for n in names)
            bank.opt.force_one = self.force_one_setting
            bank.opt.param_groups[0]['audit_layer'] = f'layer_{k+1}'
        assert type(self.mixer.opt) is prior.norm.NonnegativeAdam


def scale_stats(cortex):
    rows=[]
    for k,bank in enumerate(cortex.layers):
        named=parameter_split(bank)
        omega=getattr(bank.opt,'omega',None)
        if omega is None: omega=[torch.zeros_like(p) for n,p in named]
        for group,names in [('features',FEATURE_NAMES),('readouts',READOUT_NAMES)]:
            scales=torch.cat([(importance_scale(o) if n in FEATURE_NAMES and isinstance(bank.opt,FeatureAdam)
                              and not bank.opt.force_one else torch.ones_like(p)).flatten()
                             for (n,p),o in zip(named,omega) if n in names])
            rows.append(dict(layer=f'layer_{k+1}',group=group,min=float(scales.min()),
                median=float(scales.median()),max=float(scales.max()),parameters=scales.numel()))
    rows.append(dict(layer='mixer',group='mixer',min=1.,median=1.,max=1.,parameters=cortex.mixer.raw.numel()))
    return rows


def run_life(seed,cortex='meta_base',force_one=False,**kwargs):
    assert seed in SEEDS and cortex in CORTICES
    deep = FeatureCortex if cortex == 'si_features' else prior.w.DeepCortex
    with patch.object(prior,'TrackedLife',replay.ReplayLife), \
         patch.object(prior,'DayNightWorld',replay.DepartureWorld), \
         patch.object(prior,'source_hashes',source_hashes), \
         patch.object(prior,'CORTICES',CORTICES), \
         patch.object(prior,'BASE_DEEP',deep), \
         patch.object(replay.ReplayLife,'replay_arm','replay_base'), \
         patch.object(FeatureCortex,'force_one_setting',force_one):
        return prior.run_life(seed,cortex,**kwargs)


load_checkpoint = w14.load_checkpoint


def selected_seeds(estimate):
    return SEEDS

def smoke_job(label,arm,force_one=False,stop_at=512,resume=None):
    prior.m10._threads()
    out=ROOT/'results/w14b'
    cp=out/f'smoke-{label}.pkl'; receipt=out/f'smoke-{label}.json'
    config=dict(arm=arm,force_one=force_one,stop_at=stop_at,resume=str(resume) if resume else None)
    if cp.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['config']==config and r['source_hashes']==source_hashes() and r['sha256']==hashlib.sha256(cp.read_bytes()).hexdigest():
            print('SMOKE cached '+label,flush=True);return
    start=time.perf_counter()
    os.environ['W12_SMOKE_PROGRESS']='1'
    with StepAudit() as audit:
        run_life(186,arm,force_one=force_one,stop_at=stop_at,resume=resume,checkpoint=cp)
    dump(receipt,dict(config=config,source_hashes=source_hashes(),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,step_audit=audit.rows))
    print('SMOKE '+label+' '+str(time.perf_counter()-start),flush=True)


def timing():
    prior.m10._threads()
    parts_by={};bounds={};times={}
    for arm in CORTICES:
        with patch.object(prior.w,'GeoMixer',prior.norm.NormalizedMixer):
            obj=(FeatureCortex if arm=='si_features' else prior.w.DeepCortex)()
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
    estimate['required_count']=5
    assert estimate['total_parts'] <= 250, f"STOP: {estimate['total_parts']} parts exceeds 250"
    return estimate


class StepAudit:
    """Smoke only: inspect every proposed update and every old-importance scale."""
    def __enter__(self):
        self.rows={}
        original=FeatureAdam.step
        adam_step=torch.optim.Adam.step
        mixer_step=prior.norm.NonnegativeAdam.step
        def feature_step(opt,closure=None):
            params=[p for g in opt.param_groups for p in g['params']]
            mask=opt.param_groups[0]['si_mask']
            omega=getattr(opt,'omega',None)
            if omega is None: omega=[torch.zeros_like(p) for p in params]
            scales=torch.cat([(torch.ones_like(o) if opt.force_one else importance_scale(o)).flatten()
                              for o,m in zip(omega,mask) if m])
            assert 0<float(scales.min())<=float(scales.max())<=1
            assert float(scales.median())>=.3
            label=opt.param_groups[0]['audit_layer']
            row=self.rows.setdefault(label,dict(steps=0,feature_min=1.,feature_median_min=1.,feature_max=0.,readout_scale=1.))
            row['steps']+=1
            row['feature_min']=min(row['feature_min'],float(scales.min()))
            row['feature_median_min']=min(row['feature_median_min'],float(scales.median()))
            row['feature_max']=max(row['feature_max'],float(scales.max()))
            proposal=[]
            def capture(inner,*args,**kwargs):
                result=adam_step(inner,*args,**kwargs)
                proposal.extend(p.detach().clone() for p in params)
                return result
            with patch.object(torch.optim.Adam,'step',capture): result=original(opt,closure)
            for p,q,m,o in zip(params,proposal,mask,opt.omega):
                if not m:
                    assert torch.equal(p,q), 'readout displacement was scaled'
                    assert torch.count_nonzero(o)==0
            return result
        def mixer(opt,closure=None):
            assert type(opt) is prior.norm.NonnegativeAdam
            self.rows.setdefault('mixer',dict(steps=0,scale=1.))['steps']+=1
            return mixer_step(opt,closure)
        self.contexts=[patch.object(FeatureAdam,'step',feature_step),patch.object(prior.norm.NonnegativeAdam,'step',mixer)]
        for context in self.contexts:context.__enter__()
        return self
    def __exit__(self,*args):
        for context in reversed(self.contexts):context.__exit__(*args)


def smoke():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import importlib.util
    spec=importlib.util.spec_from_file_location('check_w14b',ROOT/'kaggle/w14b/check_state.py')
    check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
    out=ROOT/'results/w14b';out.mkdir(parents=True,exist_ok=True)
    estimate=timing();dump(out/'timing.json',estimate)
    print('TIMING '+json.dumps(estimate),flush=True)
    payload=dict(ok=False,source_hashes=source_hashes(),estimate=estimate,checks=[])
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        for job in [pool.submit(smoke_job,*a) for a in [('base','meta_base'),('one','si_features',True),('si','si_features')]]:
            job.result()
    a,b=[load_checkpoint(out/f'smoke-{n}.pkl') for n in ('base','one')]
    bc=b['state']['life'].cortex
    # Remove treatment-only optimizer metadata; retain all Adam moments and clocks.
    for opt in [bank.opt for bank in bc.layers]:
        del opt.omega
        opt.__class__=torch.optim.Adam
        del opt.force_one
        del opt.param_groups[0]['audit_layer']
        del opt.param_groups[0]['si_mask']
    check.compare(a['state'],b['state']);assert torch.equal(a['torch_rng'],b['torch_rng'])
    payload['checks'].append(dict(check='forced_one_exact',seed=186,decisions=512,parameters_optimizer_rng_traces_stores_choices_bits=True))
    si=load_checkpoint(out/'smoke-si.pkl')
    stats=scale_stats(si['state']['life'].cortex)
    for row in stats:
        print('SCALE '+json.dumps(row),flush=True)
        assert 0<row['min']<=row['median']<=row['max']<=1 and row['median']>=.3
        if row['group']!='features':assert row['min']==row['max']==1
    payload['scales_512']=stats
    payload['every_step_audit']=json.loads((out/'smoke-si.json').read_text())['step_audit']
    assert all(r['steps']>0 for r in payload['every_step_audit'].values())
    for arm,label in [('meta_base','base'),('si_features','si')]:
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
    assert seed in SEEDS and cortex in CORTICES and 1<=part<=parts<=64
    assert kernel_id==f'ezzzzzx/w14b-{cortex.replace("_","-")}-s{seed}-p{part}'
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
    assert payload['estimate']['total_parts'] <= 250
    base = ROOT / 'kaggle/w14b'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w14b', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    manifest = []
    for seed in selected_seeds(payload['estimate']):
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w14b-{cortex.replace("_", "-")}-s{seed}' + f'-p{part}'
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w14b-')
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
    hits = list(Path('/kaggle/input').rglob('w14b_si_features.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w14b_si_features as w11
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
    payload=smoke() if args.smoke else json.loads((ROOT/'results/w14b/smoke.json').read_text())
    if args.stage:
        stage(payload)
        dump(ROOT/'kaggle/w14b/plan.json',payload['estimate'])

if __name__=='__main__':
    import w14b_si_features
    w14b_si_features.main()
