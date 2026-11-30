"""W11 numeric tables. Missing scored lives stay null; bars are never retuned."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'kaggle/w11b'
SEEDS = tuple(range(132,138))
CORTICES = ('deep_4_norm',)
REDUCED_SEEDS = tuple(range(132,138))
REDUCED_CORTICES = ('bank_1','deep_4')


def add_filters(parser):
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--cortices', nargs='+', choices=CORTICES, default=CORTICES)


def selection(seeds, cortices):
    return (tuple(s for s in SEEDS if s in seeds),
            tuple(c for c in CORTICES if c in cortices))


def filter_manifest(manifest, seeds, cortices):
    return [j for j in manifest if j['seed'] in seeds and j['cortex'] in cortices]


def w10_validator():
    spec = importlib.util.spec_from_file_location('w10_summary', ROOT / 'kaggle/w10/summarize.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate(job, dest):
    dest = Path(dest)
    payload = json.loads((dest / job['output']).read_text())
    hashes = json.loads((BASE / 'code-sha256.json').read_text())
    assert payload['code_sha256'] == hashes
    for k in ('seed','cortex','part','parts','kernel_id'):
        assert payload[k] == job[k]
    assert payload['workers'] == 1 and len(payload['runs']) == 1
    row = payload['runs'][0]
    assert row['seed'] == job['seed'] and row['cortex'] == job['cortex']
    final = job['part'] == job['parts']
    assert row['complete'] == final
    assert math.isfinite(payload['wall_s']) and payload['wall_s'] > 0
    if not final:
        assert row['decision'] == 4096 * job['part'] // job['parts']
        cp = dest / payload['checkpoint_file']
        assert cp.name == f"{job['cortex']}-s{job['seed']}-p{job['part']}.pkl"
        assert hashlib.sha256(cp.read_bytes()).hexdigest() == payload['checkpoint_sha256']
        return payload
    assert row['L'] == 4096 and row['period'] == 128 and row['arm'] == 'pressure_retina'
    assert row['night_enabled'] is True and row['finite'] is True
    cps = row['checkpoints']
    assert [cp['decision'] for cp in cps] == list(range(512,4097,512))
    assert all(math.isfinite(cp['open']) and cp['n'] == len(cp['rooms']) and
               all(math.isfinite(r['bits']) for r in cp['rooms']) for cp in cps)
    assert abs(sum(cp['open'] for cp in cps)/8 - row['T_open']) <= 1e-12
    assert row['final'] == cps[-1]['open']
    visits = row['sleep_visits']
    assert all(0 <= v['t'] < 4096 and 1 <= v['length'] <= 8 and v['t']+v['length'] <= 4096
               and (v['length'] == 8 or v['t']+v['length'] == 4096) for v in visits)
    assert all(b['t'] >= a['t']+a['length'] for a,b in zip(visits,visits[1:]))
    asleep = {t for v in visits for t in range(v['t'],v['t']+v['length'])}
    nights = sum(t%256 >= 192 for t in asleep)
    assert row['sleep_decisions'] == len(asleep) and row['sleep_share'] == len(asleep)/4096
    assert row['night_sleep_decisions'] == nights
    assert row['night_sleep_share'] == (nights / len(asleep) if asleep else None)
    assert [r['t'] for r in row['input_rooms']] == list(range(4096))
    assert all(bool(r['asleep']) == (r['t'] in asleep) for r in row['input_rooms'])
    assert all(s['intact'] and s['param_delta'] > 0 for s in row['sleep_checks'])
    w10_validator().validate_retina(row, asleep)
    sys.path.insert(0,str(ROOT))
    import w6_world
    assert row['birth_log'] == w6_world.expected_birth_log(job['seed'],128,4096)
    world = w6_world.World6(job['seed'],128)
    births = {e['decision']:e for e in row['birth_log']}
    for r in row['input_rooms']:
        if r['t'] in births:
            e = births[r['t']]
            world.kind[e['slot']] = e['newborn_kind']
        assert r['kind'] == world.kind[r['slot']]
    day = [r for r in row['input_rooms'] if r['asleep'] and r['t']%256 < 192]
    noise = sum(r['kind']=='N' for r in day)
    assert row['day_sleep_decisions'] == len(day) and row['day_noise_sleep_decisions'] == noise
    assert row['day_noise_sleep_share'] == (noise/len(day) if day else None)
    logs = row['glance_log']
    assert sum(g['wake'] for g in logs) == 4096-len(asleep)
    assert all(g['n']==64 and math.isfinite(g['bits']) and len(g['sha256'])==64 for g in logs)
    assert row['preq_symbols'] == sum(g['n'] for g in logs if g['preq'])
    assert math.isclose(row['preq_bits'], sum(g['bits'] for g in logs if g['preq']), rel_tol=1e-14, abs_tol=1e-9)
    assert row['preq_bps'] == row['preq_bits'] / row['preq_symbols']
    depth = 1 if job['cortex'] == 'bank_1' else 4
    initial = [1.] if depth==1 else [1.]*4 if job['cortex']=='deep_4_open' else [1.,0.,0.,0.]
    assert row['initial_mixer_weights'] == initial
    assert [r['decision'] for r in row['mixer_history']] == list(range(512,4097,512))
    assert all(len(r[k])==depth and all(math.isfinite(v) for v in r[k])
               for r in row['mixer_history'] for k in ('weights','mean_weights'))
    assert all(v >= 0 for r in row['mixer_history'] for k in ('weights', 'mean_weights') for v in r[k])
    assert len(row['final_mixer_weights'])==4
    assert all(math.isfinite(v) and v >= 0 for v in row['final_mixer_weights'])
    assert all(sum(r[k]) > 0 for r in row['mixer_history'] for k in ('weights','mean_weights'))
    assert row['final_mixer_weights']==row['mixer_history'][-1]['weights']
    return payload


def cell(v):
    return 'NA' if v is None else f'{v:.9f}'


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)] + [
        '| '+' | '.join(str(v) for v in row)+' |' for row in rows]



def load_reference():
    """Reuse W11's scored final artifacts, checking their original code hashes."""
    import tempfile
    spec=importlib.util.spec_from_file_location('w11_reference_summary',ROOT/'kaggle/w11/summarize.py')
    old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    manifest=json.loads((ROOT/'kaggle/w11/manifest.json').read_text())
    rows, provenance={},[]
    for job in manifest:
        if job['seed'] not in SEEDS or job['cortex'] not in ('bank_1','deep_4') or job['part']!=job['parts']:
            continue
        path=ROOT/'results/w11'/job['folder']/job['output']
        payload=json.loads(path.read_text())
        row=payload['runs'][0]
        total=sum(g['bits'] for g in row['glance_log'] if g['preq'])
        assert math.isclose(row['preq_bits'],total,rel_tol=1e-14,abs_tol=1e-9)
        assert row['preq_bps']==row['preq_bits']/row['preq_symbols']
        # Original validator has an exact-sum check: validate a temporary view
        # using the W11 fix's tolerance, retaining every original measurement.
        original_bits,original_bps=row['preq_bits'],row['preq_bps']
        row['preq_bits'],row['preq_bps']=total,total/row['preq_symbols']
        with tempfile.TemporaryDirectory(prefix='w11b-reference-') as tmp:
            (Path(tmp)/job['output']).write_text(json.dumps(payload,allow_nan=False))
            old.validate(job,tmp)
        row['preq_bits'],row['preq_bps']=original_bits,original_bps
        rows[job['seed'],job['cortex']]=row
        provenance.append(dict(seed=job['seed'],cortex=job['cortex'],path=str(path.relative_to(ROOT)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),code_sha256=payload['code_sha256']))
    assert len(rows)==12
    return rows,provenance


def summarize(out, pending=False, seeds=SEEDS, cortices=CORTICES):
    seeds,cortices=selection(seeds,cortices)
    out=Path(out)
    smoke=json.loads((out/'smoke.json').read_text())
    assert smoke['ok']
    by,provenance=load_reference()
    jobs=filter_manifest(json.loads((BASE/'manifest.json').read_text()),seeds,cortices)
    kernels=[]
    for job in jobs:
        path=out/job['folder']/job['output']
        if pending and not path.exists(): continue
        payload=validate(job,path.parent)
        kernels.append({k:payload[k] for k in ('seed','cortex','part','parts','kernel_id','wall_s')})
        if job['part']==job['parts']:
            by[job['seed'],job['cortex']]=payload['runs'][0]
    scored=sum((s,'deep_4_norm') in by for s in seeds)
    if not pending: assert scored==len(seeds)
    registered=seeds==SEEDS
    lines,gaps=[],{}
    for rhs,field,threshold in [('bank_1','T_open',-.05),('bank_1','preq_bps',-.10),('deep_4','T_open',None)]:
        vals=[by[s,'deep_4_norm'][field]-by[s,rhs][field] if (s,'deep_4_norm') in by else None for s in seeds]
        have=[v for v in vals if v is not None]
        count=sum(v<=threshold for v in have) if threshold is not None else None
        data=dict(per_seed=dict(zip(seeds,vals)),mean=sum(have)/len(have) if have else None,n=len(have),
            threshold=threshold,count=count,required_count=5 if registered and threshold is not None else None,
            lower_count=sum(v<0 for v in have))
        gaps[f'deep_4_norm-{rhs}/{field}']=data
        lines+=table(['comparison',*map(str,seeds),'Mean','Threshold <=','Count <=','Required','N'],[
            [f'deep_4_norm - {rhs}: {field}',*map(cell,vals),cell(data['mean']),cell(threshold),
             count if count is not None else 'NA',data['required_count'] or 'NA',len(have)]])+['']
    metrics={}
    for field in ('night_sleep_share','sleep_share','T_open','preq_bps','final','wall_s'):
        metrics[field]={}; rows=[]
        for cortex in ('deep_4_norm','bank_1','deep_4'):
            vals=[by[s,cortex][field] if (s,cortex) in by else None for s in seeds]
            have=[v for v in vals if v is not None]
            data=dict(per_seed=dict(zip(seeds,vals)),mean=sum(have)/len(have) if have else None,n=len(have))
            metrics[field][cortex]=data
            rows.append([cortex,*map(cell,vals),cell(data['mean']),len(have)])
        lines+=table([field,*map(str,seeds),'Mean','N'],rows)+['']
        if field=='night_sleep_share':
            data=metrics[field]['deep_4_norm']
            lines+=table(['quantity','mean','Threshold >=','N'],[['deep_4_norm night_sleep_share',cell(data['mean']),'.55',data['n']]])+['']
    mixer=[dict(seed=s,cortex='deep_4_norm',**row) for s in seeds if (s,'deep_4_norm') in by for row in by[s,'deep_4_norm']['mixer_history']]
    lines+=table(['seed','decision','mean raw weights','raw weights','effective weights'],[
        [r['seed'],r['decision'],', '.join(map(cell,r['mean_weights'])),', '.join(map(cell,r['weights'])),
         ', '.join(cell(v/sum(r['weights'])) for v in r['weights'])] for r in mixer])+['']
    lines+=table(['seed','cortex',*map(str,range(512,4097,512)),'T_open'],[
        [s,c,*[cell(x['open']) for x in by[s,c]['checkpoints']],cell(by[s,c]['T_open'])]
        for s in seeds for c in ('deep_4_norm','bank_1','deep_4') if (s,c) in by])+['']
    lines+=table(['seed','part','parts','wall s'],[[r['seed'],r['part'],r['parts'],cell(r['wall_s'])] for r in kernels])+['']
    lines+=table(['Scored new lives','Expected','Reused W11 lives','Smoke ok','Measured local part s','Estimated Kaggle part bound s'],[
        [scored,len(seeds),2*len(seeds),int(smoke['ok']),cell(smoke['estimate']['measured_local_part_s']),cell(smoke['estimate']['segment_wall_s']['deep_4_norm'])]])
    bars=[dict(quantity='deep_4_norm-bank_1/T_open',threshold=-.05,comparison='<=',required_count=5,n=6),
          dict(quantity='deep_4_norm-bank_1/preq_bps',threshold=-.10,comparison='<=',required_count=5,n=6),
          dict(quantity='deep_4_norm/night_sleep_share',threshold=.55,comparison='>=',n=6)] if registered else []
    result=dict(seeds=seeds,cortices=cortices,L=4096,period=128,scored_lives=scored,expected_lives=len(seeds),
        gaps=gaps,metrics=metrics,bars=bars,mixer_history=mixer,kernels=kernels,
        runs=[by[s,c] for s in seeds for c in ('deep_4_norm','bank_1','deep_4') if (s,c) in by],
        reused_w11=provenance,smoke=smoke)
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f'{scored}/{len(seeds)} new scored lives; {2*len(seeds)} reused W11 lives',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results/w11b')
    parser.add_argument('--pending',action='store_true')
    add_filters(parser)
    args=parser.parse_args()
    summarize(args.out,args.pending,args.seeds,args.cortices)
