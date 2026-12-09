"""W14b numeric tables. Missing scored lives stay null; bars are never retuned."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'kaggle/w14b'
PLAN = json.loads((BASE/'plan.json').read_text()) if (BASE/'plan.json').exists() else {}
SEEDS = tuple(range(186,192))
assert not PLAN or tuple(PLAN['seeds']) == SEEDS
N = len(SEEDS)
REQUIRED = 5
CORTICES = ('meta_base','si_features')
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


def validate_visit_contexts(row):
    """Independently reconstruct awake room/corridor decisions from action plans."""
    sys.path.insert(0,str(ROOT))
    import w4_world
    choices={r['t']:r['target'] for r in row['choices']}
    assert len(choices)==len(row['choices'])
    plan=[];tags=[]
    for v in row['input_rooms']:
        t=v['t']
        if v['asleep']:
            assert t not in choices
            tags.append(-1)
            continue
        if t in choices:
            assert not plan
            plan=w4_world.shortest(v['slot'],choices[t],18)+['stay']*8
        action=plan.pop(0)
        tags.append(v['slot'] if action=='stay' else 18)
    for r in row['visits']:
        slot=r['slot']
        assert all(c==slot for c in tags[r['start_t']:r['end_t']]), 'visit contains travel or sleep'
        if r['before_next_t'] is None:continue
        gap=tags[r['end_t']:r['before_next_t']]
        assert tags[r['before_next_t']]==slot
        assert not any(c==slot for c in gap), 'unlogged intervening visit'
        assert sum(0<=c<18 and c!=slot for c in gap)==r['other_room_decisions'], 'other-room count mismatch'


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
    depth = 4
    initial = [1.] if depth==1 else [1.]*4 if job['cortex']=='deep_4_open' else [1.,0.,0.,0.]
    assert row['initial_mixer_weights'] == initial
    assert [r['decision'] for r in row['mixer_history']] == list(range(512,4097,512))
    assert all(len(r[k])==depth and all(math.isfinite(v) for v in r[k])
               for r in row['mixer_history'] for k in ('weights','mean_weights'))
    assert len(row['final_mixer_weights']) == depth
    assert all(math.isfinite(v) for v in row['final_mixer_weights'])
    if job['cortex'] in CORTICES:
        assert all(v >= 0 for r in row['mixer_history'] for k in ('weights','mean_weights') for v in r[k])
        assert all(v >= 0 for v in row['final_mixer_weights'])
        assert all(sum(r[k]) > 0 for r in row['mixer_history'] for k in ('weights','mean_weights'))
    else:
        assert row['final_mixer_weights'] == [1.]
    assert row['final_mixer_weights']==row['mixer_history'][-1]['weights']
    visits=row['visits']
    seen=set()
    for r in visits:
        key=(r['slot'],r['born'],r['start_t'],r['end_t'])
        assert key not in seen
        seen.add(key)
        assert r['age']==r['end_t']-r['born'] and r['age']>=512
        assert r['start_t']<r['end_t']<=4096 and r['exam_symbols']==256
        assert math.isfinite(r['end_bits']) and len(r['exam_sha256'])==64
        if r['before_next_t'] is not None:
            assert r['end_t']<=r['before_next_t']<4096
            assert r['gap_decisions']==r['before_next_t']-r['end_t']
            assert 0<=r['other_room_decisions']<=r['gap_decisions']
            assert math.isfinite(r['forgetting_bps'])
            assert r['forgetting_bps']==r['before_next_bits']-r['end_bits']
    validate_visit_contexts(row)
    assert row['adapter_resets']==[]
    budget=row['replay_budget']
    assert budget['sleep_decisions']==len(asleep)
    assert budget['glances']==budget['nonempty']<=budget['sleep_decisions']
    assert budget['symbols']==64*budget['glances']
    assert budget['glances']==sum(not g['wake'] for g in logs)
    assert len(row['replay_audit'])==min(3,len(asleep))
    # Reconstruct departure clocks independently from physical room transitions.
    left=[None]*18
    audit_by_t={a['t']:a for a in row['replay_audit']}
    for t,v in enumerate(row['input_rooms']):
        if t in audit_by_t:
            for r in audit_by_t[t]['rooms']:
                c=r['slot']
                expected=0 if c==v['slot'] or c==18 or left[c] is None else t-left[c]
                assert r['staleness']==expected, 'replay staleness clock'
        if t+1<len(row['input_rooms']):
            nxt=row['input_rooms'][t+1]
            if nxt['slot']!=v['slot']:
                assert not v['asleep']
                left[v['slot']]=t+1
    for audit in row['replay_audit']:
        assert audit['t'] in asleep and audit['glances'] in (0,1)
        rooms=audit['rooms']
        assert bool(rooms)==bool(audit['glances'])
        if rooms:
            assert abs(sum(r['weighted_share'] for r in rooms)-1)<1e-12
            assert sum(r['selected'] for r in rooms)==audit['glances']
            denom=sum(r['stored']*(1+r['staleness']) for r in rooms)
            for r in rooms:
                assert r['staleness']>=0
                assert math.isclose(r['weighted_share'],r['stored']*(1+r['staleness'])/denom,abs_tol=1e-12)
    assert [(s['layer'],s['group']) for s in row['scale_stats']]==[(f'layer_{k}',g) for k in range(1,5) for g in ('features','readouts')]+[('mixer','mixer')]
    assert all(s['min']==s['median']==s['max']==1 for s in row['scale_stats'] if s['group']!='features')
    for stats in row['scale_stats']:
        assert 0 < stats['min'] <= stats['median'] <= stats['max'] <= 1
    return payload


def mean(xs):
    xs=[x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None


def cell(x):
    return 'NA' if x is None else f'{x:.6f}'


def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)] + [
        '| '+' | '.join(map(str,r))+' |' for r in rows]


def room_metrics(row):
    # Exact W11 floors, conditioned on the recorded clean source history.
    sys.path.insert(0,str(ROOT))
    import w11_headroom as floors
    rr=floors.replay(row,'w14b')
    old=[];new=[];points=[]
    for cp in row['checkpoints']:
        rs=[r for r in rr if r['decision']==cp['decision']]
        olds=[r for r in rs if r['age']>=512]
        newborn=[r for r in rs if r['newborn']]
        om=mean([r['excess_bps'] for r in olds])
        nm=mean([r['bits'] for r in newborn])
        if cp['decision'] in (3072,3584,4096):old.append(om)
        new.append(nm)
        points.append(dict(**cp,old_rooms=len(olds),old_excess=om,newborn_rooms=len(newborn),
                           newborn_bits=nm,floors=[dict(slot=r['slot'],floor_bps=r['floor_bps'],
                           excess_bps=r['excess_bps']) for r in rs]))
    return mean(old),mean(new),points


def summarize(out,pending=False,seeds=SEEDS,cortices=CORTICES):
    seeds,cortices=selection(seeds,cortices)
    out=Path(out);smoke=json.loads((out/'smoke.json').read_text())
    assert smoke['ok']
    jobs=filter_manifest(json.loads((BASE/'manifest.json').read_text()),seeds,cortices)
    by={};kernels=[]
    for job in jobs:
        path=out/job['folder']/job['output']
        if pending and not path.exists():continue
        p=validate(job,path.parent)
        kernels.append({k:p[k] for k in ('seed','cortex','part','parts','kernel_id','wall_s')})
        if job['part']!=job['parts']:continue
        row=p['runs'][0]
        old,new,points=room_metrics(row)
        paired=[r for r in row['visits'] if r['forgetting_bps'] is not None]
        by[job['seed'],job['cortex']]=dict(seed=row['seed'],cortex=row['cortex'],T_open=row['T_open'],
            old_late_excess=old,mean_forgetting=mean([r['forgetting_bps'] for r in paired]),
            paired_visits=len(paired),newborn_exam_bits=new,night_sleep_share=row['night_sleep_share'],
            sleep_decisions=row['sleep_decisions'],night_sleep_decisions=row['night_sleep_decisions'],
            preq_bits=row['preq_bits'],preq_symbols=row['preq_symbols'],preq_bps=row['preq_bps'],
            replay_budget=row['replay_budget'],forgetting_exam_wall_s=row['forgetting_exam_wall_s'],scale_stats=[dict(layer=r['layer']+'/'+r['group'],median=r['median']) for r in row['scale_stats']])
        print(f"floors seed {job['seed']} {job['cortex']}: {len(points)} checkpoints",flush=True)
    if not pending:assert len(by)==len(seeds)*len(cortices)
    def get(s,c,k):return by.get((s,c),{}).get(k)
    def gap(s,k):
        a,b=get(s,CORTICES[0],k),get(s,CORTICES[1],k)
        return b-a if a is not None and b is not None else None
    deltas=[dict(seed=s,**{k:gap(s,k) for k in ('T_open','old_late_excess','mean_forgetting','preq_bits','preq_bps','newborn_exam_bits')}) for s in seeds]
    baseline=mean([get(s,'meta_base','mean_forgetting') for s in seeds])
    baseline_n=sum(get(s,'meta_base','mean_forgetting') is not None for s in seeds)
    precondition=(baseline>=.10) if seeds==SEEDS and baseline_n==N else None
    preq_delta=mean([d['preq_bps'] for d in deltas])
    bars=dict(precondition=dict(mean_forgetting=baseline,threshold=.10,comparison='>=',n=N,
                               measured_seeds=sum(get(s,'meta_base','mean_forgetting') is not None for s in seeds),
                               met=precondition),
              forgetting=dict(threshold=-.05,required_count=REQUIRED,n=N,
                count=sum(d['mean_forgetting'] is not None and d['mean_forgetting']<=-.05 for d in deltas),
                observed_n=sum(d['mean_forgetting'] is not None for d in deltas)),
              T_open=dict(threshold=-.05,required_count=REQUIRED,n=N,
                count=sum(d['T_open'] is not None and d['T_open']<=-.05 for d in deltas),
                observed_n=sum(d['T_open'] is not None for d in deltas)),
              living=dict(threshold=.02,comparison='<=',mean_delta=preq_delta,
                observed_n=sum(d['preq_bps'] is not None for d in deltas),
                met=(preq_delta<=.02) if preq_delta is not None and all(d['preq_bps'] is not None for d in deltas) and seeds==SEEDS else None),
              void=None if precondition is None else not precondition)
    lines=table(['Seed','si_features − base mean forgetting','si_features − base T_open','si_features − base old late excess',
                 'si_features − base prequential bits','si_features − base prequential bits/symbol','si_features − base newborn exams'],[
        [d['seed'],cell(d['mean_forgetting']),cell(d['T_open']),cell(d['old_late_excess']),
         cell(d['preq_bits']),cell(d['preq_bps']),cell(d['newborn_exam_bits'])] for d in deltas])+['']
    lines+=table(['Quantity','Measured','Bar','Measured N'],[
        ['meta_base mean old-room forgetting',cell(baseline),'≥ 0.10',bars['precondition']['measured_seeds']],
        ['si_features − base forgetting ≤ −0.05',bars['forgetting']['count'],f'≥ {REQUIRED} of {N}',bars['forgetting']['observed_n']],
        ['si_features − base T_open ≤ −0.05',bars['T_open']['count'],f'≥ {REQUIRED} of {N}',bars['T_open']['observed_n']],
        ['si_features − base prequential bits/symbol (mean)',cell(preq_delta),'≤ +0.02',bars['living']['observed_n']],
        ['Bars void',str(bars['void']),'precondition < 0.10',baseline_n]])+['']
    lines+=table(['Seed','Arm','Mean forgetting','Paired visits','Night sleep share','Prequential bits','Prequential bits/symbol','Newborn exam bits'],[
        [s,c,cell(get(s,c,'mean_forgetting')),get(s,c,'paired_visits'),cell(get(s,c,'night_sleep_share')),
         cell(get(s,c,'preq_bits')),cell(get(s,c,'preq_bps')),cell(get(s,c,'newborn_exam_bits'))] for s in seeds for c in cortices])+['']
    lines+=table(['Arm mean','Night sleep share','Prequential bits/symbol','Newborn exam bits'],[
        [c,cell(mean([get(s,c,'night_sleep_share') for s in seeds])),
         cell(mean([get(s,c,'preq_bps') for s in seeds])),
         cell(mean([get(s,c,'newborn_exam_bits') for s in seeds]))] for c in cortices])+['']
    lines += [f'Scored lives: {len(by)}/{len(seeds)*len(cortices)}. Missing measurements are NA.',
        'T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.',
        'Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.',
        'Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.',
        'Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.',
        'Replay: both arms uniformly sample one 64-symbol stored glance per nonempty sleep decision. W12 world, losses, traces, controller and probes are unchanged. SI scales the inherited optimizer displacement using old importance; importance accumulates abs(clipped gradient times applied displacement). SI applies only to nu, theta, B_re, B_im, embedding.weight and channel_emb. W/P1/P2/V readouts and the normalized mixer retain unscaled updates.',
        'Night sleep shares are report-only. W14b bars are unchanged; all registered seeds are required for the precondition and mean cost bar. No verdict is assigned.','']
    lines+=table(['Seed','Arm','Layer','End scale median'],[[s,c,r['layer'],cell(r['median'])] for s in seeds for c in cortices for r in by.get((s,c),{}).get('scale_stats',[])])+['']
    lines+=table(['Seed','Arm','Part','Wall s'],[[k['seed'],k['cortex'],k['part'],cell(k['wall_s'])] for k in kernels])
    result=dict(seeds=seeds,cortices=cortices,L=4096,scored_lives=len(by),expected_lives=len(seeds)*len(cortices),
                deltas=deltas,bars=bars,runs=list(by.values()),kernels=kernels)
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results/w14b')
    parser.add_argument('--pending',action='store_true')
    add_filters(parser)
    args=parser.parse_args()
    summarize(args.out,args.pending,args.seeds,args.cortices)
