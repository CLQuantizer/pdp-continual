"""Read-only analysis of scored W11b/W11c JSON; no experiment imports or lives."""
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/w11c'
POINTS = list(range(512, 4097, 512))

def mean(xs):
    return float(np.mean(xs)) if len(xs) else None

def summary(xs):
    x = np.asarray(xs, dtype=float)
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.
    margin = float(stats.t.ppf(.975, len(x)-1)) * se if len(x) > 1 else 0.
    return dict(n=len(x), mean=mean(x), ci95=[mean(x)-margin, mean(x)+margin], better=int(sum(x < 0)))

def observed_times(r):
    # Recover actions from the recorded target choices, pausing plans during sleep.
    # This excludes corridor moves and sleeping presence from room observations.
    choices = {c['t']: c['target'] for c in r['choices']}
    pos, plan, obs, learnable_stays = 0, [], {}, 0
    assert [v['t'] for v in r['input_rooms']] == list(range(r['L']))
    for v in r['input_rooms']:
        t = v['t']
        assert v['slot'] == pos
        if v['asleep']:
            assert t not in choices
            continue
        if t in choices:
            assert not plan
            dst = choices[t]
            right, left = (dst-pos) % 18, (pos-dst) % 18
            plan = ([1]*right if right < left else [-1]*left) + [0]*8
        assert plan
        action = plan.pop(0)
        if action:
            pos = (pos+action) % 18
        else:
            obs.setdefault(pos, []).append(t)
            learnable_stays += v['kind'] not in ('N', 'Z')
    assert learnable_stays * 64 == r['preq_symbols']
    assert sum(v['asleep'] for v in r['input_rooms']) == r['sleep_decisions']
    return obs

pairs, room_rows, sources = [], [], []
for cohort in ('w11b', 'w11c'):
    doc = json.loads((ROOT / f'results/{cohort}/results.json').read_text())
    index = {(r['seed'], r['cortex']): r for r in doc['runs']}
    for seed in doc['seeds']:
        arms = []
        for cortex in ('deep_4_norm', 'bank_1'):
            r = index[seed, cortex]
            source_cohort = 'w11' if cohort == 'w11b' and cortex == 'bank_1' else cohort
            part = 8 if cortex == 'deep_4_norm' else 2
            path = ROOT / f'results/{source_cohort}/{cortex.replace("_", "-")}-s{seed}-p{part}/{cortex}-s{seed}-p{part}.json'
            fetched = json.loads(path.read_text())['runs'][0]
            for field in ('checkpoints', 'input_rooms', 'choices', 'birth_log', 'mixer_history', 'T_open', 'preq_bps', 'sleep_share', 'night_sleep_share'):
                assert r[field] == fetched[field], (path, field)
            assert r['complete'] and r['L'] == 4096
            assert [c['decision'] for c in r['checkpoints']] == POINTS
            assert abs(mean([c['open'] for c in r['checkpoints']])-r['T_open']) < 1e-12
            sources.append(str(path.relative_to(ROOT)))
            arms.append(r)
        deep, bank = arms
        assert deep['birth_log'] == bank['birth_log']
        observations = [observed_times(r) for r in arms]
        cp_gaps = []
        for dc, bc in zip(deep['checkpoints'], bank['checkpoints']):
            cp = dc['decision']
            keys = lambda c: {(v['slot'], v['born']): v for v in c['rooms']}
            ds, bs = keys(dc), keys(bc)
            assert ds.keys() == bs.keys()
            cp_gaps.append(dc['open']-bc['open'])
            for key, dr in ds.items():
                br = bs[key]
                assert (dr['kind'], dr['newborn']) == (br['kind'], br['newborn'])
                ages = []
                for ob in observations:
                    # Births occur at decision boundaries: observations t >= born
                    # belong to this incarnation. Completed observation is at t+1.
                    visits = [t for t in ob.get(dr['slot'], []) if dr['born'] <= t < cp]
                    ages.append(cp-(max(visits)+1) if visits else None)
                room_rows.append(dict(cohort=cohort, seed=seed, decision=cp, slot=dr['slot'], born=dr['born'],
                    newborn=dr['newborn'], kind=dr['kind'], gap=dr['bits']-br['bits'],
                    deep_bits=dr['bits'], bank_bits=br['bits'], deep_age=ages[0], bank_age=ages[1]))
            assert abs(mean([v['bits'] for v in ds.values()])-dc['open']) < 1e-12
        features = {}
        for k in ('sleep_share', 'night_sleep_share'):
            features['deep_'+k], features['bank_'+k] = deep[k], bank[k]
            features['delta_'+k] = deep[k]-bank[k]
        features['births'] = len(deep['birth_log'])
        features['learnable_births'] = sum(b['newborn_kind'] != 'N' for b in deep['birth_log'])
        w = np.asarray([m['weights'] for m in deep['mixer_history']])
        effective = w/w.sum(axis=1, keepdims=True)
        mw = np.asarray([m['mean_weights'] for m in deep['mixer_history']])
        features.update(upper_effective_cp_mean=float(effective[:, 1:].sum(axis=1).mean()),
            upper_effective_final=float(effective[-1, 1:].sum()),
            L4_effective_cp_mean=float(effective[:, 3].mean()),
            upper_raw_interval_mean=float(mw[:, 1:].sum(axis=1).mean()),
            preq_gap=deep['preq_bps']-bank['preq_bps'])
        pairs.append(dict(cohort=cohort, seed=seed, gap=deep['T_open']-bank['T_open'], cp_gaps=cp_gaps,
            early=mean(cp_gaps[:4]), late=mean(cp_gaps[4:]), features=features))

# Groups use identical room instances in both arms. Recent is last 256 completed
# decisions; never observed since birth is distinct from an observed stale room.
recent = lambda a: a is not None and a < 256
stale = lambda a: a is not None and a >= 256
GROUPS = {
 'newborn': lambda r: bool(r['newborn']),
 'older': lambda r: not r['newborn'],
 'both_recent': lambda r: recent(r['deep_age']) and recent(r['bank_age']),
 'both_stale_observed': lambda r: stale(r['deep_age']) and stale(r['bank_age']),
 'both_never_observed': lambda r: r['deep_age'] is None and r['bank_age'] is None,
 'only_deep_recent': lambda r: recent(r['deep_age']) and not recent(r['bank_age']),
 'only_bank_recent': lambda r: recent(r['bank_age']) and not recent(r['deep_age']),
 'neither_recent': lambda r: not recent(r['deep_age']) and not recent(r['bank_age']),
}
for arm in ('deep', 'bank'):
    for label, pred in [('recent', recent), ('stale_observed', stale), ('never_observed', lambda a: a is None)]:
        GROUPS[arm+'_'+label] = lambda r, arm=arm, pred=pred: pred(r[arm+'_age'])

output = dict(sources=sources, per_seed=pairs, per_room=room_rows, cohorts={})
for cohort in ('w11b', 'w11c', 'pooled'):
    pp = [p for p in pairs if cohort == 'pooled' or p['cohort'] == cohort]
    rr = [r for r in room_rows if cohort == 'pooled' or r['cohort'] == cohort]
    data = dict(n=len(pp), T_open=summary([p['gap'] for p in pp]),
        checkpoints={str(cp): summary([p['cp_gaps'][j] for p in pp]) for j, cp in enumerate(POINTS)},
        early=summary([p['early'] for p in pp]), late=summary([p['late'] for p in pp]),
        late_minus_early=summary([p['late']-p['early'] for p in pp]), groups={}, correlations={})
    for label, pred in GROUPS.items():
        subset = [r for r in rr if pred(r)]
        seedmeans = []
        cpmeans = []
        for p in pp:
            vals = [mean([r['gap'] for r in subset if r['seed'] == p['seed'] and r['decision'] == cp]) for cp in POINTS]
            vals = [v for v in vals if v is not None]
            cpmeans.extend(vals)
            if vals:
                seedmeans.append(mean(vals))
        data['groups'][label] = dict(**summary(seedmeans), room_checkpoints=len(subset),
            seed_checkpoints=len(cpmeans), room_weighted_gap=mean([r['gap'] for r in subset]))
        contributions = []
        for p in pp:
            values = []
            for cp in POINTS:
                all_rooms = [r for r in rr if r['seed'] == p['seed'] and r['decision'] == cp]
                values.append(sum(r['gap'] for r in all_rooms if pred(r))/len(all_rooms))
            contributions.append(mean(values))
        data['groups'][label]['T_open_contribution'] = summary(contributions)
    # Paired per-seed contrasts: equal checkpoint weights within each group.
    data['contrasts'] = {}
    for a, b in [('newborn', 'older'), ('both_stale_observed', 'both_recent')]:
        contrasts = []
        for p in pp:
            sm = []
            for label in (a, b):
                vals = [mean([r['gap'] for r in rr if r['seed']==p['seed'] and r['decision']==cp and GROUPS[label](r)]) for cp in POINTS]
                sm.append(mean([v for v in vals if v is not None]))
            if None not in sm:
                contrasts.append(sm[0]-sm[1])
        data['contrasts'][a+' minus '+b] = summary(contrasts)
    for feature in pp[0]['features']:
        x = np.array([p['features'][feature] for p in pp])
        y = np.array([p['gap'] for p in pp])
        if np.ptp(x) == 0:
            data['correlations'][feature] = dict(n=len(x), constant=float(x[0]), pearson=None, spearman=None)
        else:
            pearson, spearman = stats.pearsonr(x,y), stats.spearmanr(x,y)
            data['correlations'][feature] = dict(n=len(x), pearson=float(pearson.statistic), p=float(pearson.pvalue),
                spearman=float(spearman.statistic), spearman_p=float(spearman.pvalue))
    for field, pfield in [('pearson', 'p'), ('spearman', 'spearman_p')]:
        tested = sorted((v[pfield], k) for k,v in data['correlations'].items() if v[field] is not None)
        previous = 0.
        for j, (pvalue, k) in enumerate(tested):
            adjusted = min(1., max(previous, pvalue*(len(tested)-j)))
            data['correlations'][k][field+'_holm_p'] = adjusted
            previous = adjusted
    output['cohorts'][cohort] = data

output['method'] = dict(gap='deep_4_norm minus bank_1, bits/symbol; negative favors deep',
    early='checkpoints 512,1024,1536,2048', late='2560,3072,3584,4096',
    room_identity='matched seed, checkpoint, slot, born; kind and newborn agree across arms',
    recency='time since completed awake stay observation of current incarnation; movement and sleep excluded; recent age <256, stale age >=256; never observed kept separate',
    group_weighting='room mean within nonempty seed/checkpoint group, then checkpoint mean within seed, then seed mean',
    contribution='sum of group room gaps divided by all live exam rooms, then equal checkpoint and seed means; newborn+older reconstruct T_open',
    ci='95% Student t interval across independent seed means, descriptive and unadjusted',
    correlation='seed T_open gap versus feature; Pearson and Spearman; 13 varying features, Holm correction within cohort and correlation type',
    upper_weights='effective checkpoint weight = raw weight/sum(raw weights); average over eight checkpoints; interval raw means are not effective means',
    limitation='Arms follow different observation and learning histories, including room stream positions; these are observational associations, not fixed-input causal tests.')
(OUT / 'analysis.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')

cohorts = [output['cohorts'][c] for c in ('w11b', 'w11c', 'pooled')]
lines = ['Gap = deep_4_norm − bank_1, bits/symbol (negative favors deep); Pearson r/p rows correlate the per-seed T_open gap with the named feature.', '',
    '| Quantity | W11b (6 seeds) | W11c (12 seeds) | Pooled (18 seeds) |',
    '|---|---:|---:|---:|']
def row(label, cells):
    lines.append('| '+label+' | '+' | '.join(cells)+' |')
def means(label, values):
    row(label, [f'{v:+.6f}' for v in values])
means('T_open gap', [d['T_open']['mean'] for d in cohorts])
for cp in POINTS:
    means(f'Checkpoint {cp} gap', [d['checkpoints'][str(cp)]['mean'] for d in cohorts])
for field, label in [('early','Early (512–2048)'), ('late','Late (2560–4096)')]:
    means(label, [d[field]['mean'] for d in cohorts])
row('Late − early [95% CI]', [f"{d['late_minus_early']['mean']:+.6f} [{d['late_minus_early']['ci95'][0]:+.6f}, {d['late_minus_early']['ci95'][1]:+.6f}]" for d in cohorts])
for group,label in [('newborn','Newborn'), ('older','Older'), ('both_recent','Both arms recent (<256)'),
    ('both_stale_observed','Both arms stale (≥256), observed since birth'), ('both_never_observed','Neither arm observed since birth'),
    ('only_deep_recent','Only deep recent'), ('only_bank_recent','Only bank recent')]:
    row(label+' gap (room-checkpoints)', [f"{d['groups'][group]['mean']:+.6f} ({d['groups'][group]['room_checkpoints']})" for d in cohorts])
for group,label in [('newborn','Newborn'), ('older','Older')]:
    means(label+' contribution to T_open gap', [d['groups'][group]['T_open_contribution']['mean'] for d in cohorts])
for feature,label in [('deep_sleep_share','Deep sleep share'), ('bank_sleep_share','Bank sleep share'), ('delta_sleep_share','Δ sleep share'),
    ('deep_night_sleep_share','Deep night sleep share'), ('bank_night_sleep_share','Bank night sleep share'), ('delta_night_sleep_share','Δ night sleep share'),
    ('births','Birth count'), ('learnable_births','Learnable birth count'), ('upper_effective_cp_mean','Mean effective L2–L4 weight'),
    ('upper_effective_final','Final effective L2–L4 weight'), ('L4_effective_cp_mean','Mean effective L4 weight'),
    ('upper_raw_interval_mean','Mean raw interval L2–L4 weight'), ('preq_gap','Prequential gap')]:
    cells = []
    for d in cohorts:
        v = d['correlations'][feature]
        cells.append(f"{v['pearson']:+.3f} / {v['p']:.3f}" if v['pearson'] is not None else f"undefined (all {v['constant']:.0f})")
    row('Pearson r/p: '+label, cells)
row('Spearman ρ/p: mean effective L4 weight', [f"{d['correlations']['L4_effective_cp_mean']['spearman']:+.3f} / {d['correlations']['L4_effective_cp_mean']['spearman_p']:.3f}" for d in cohorts])
lines += ['',
    '1. The advantage fades: early −0.116, late +0.004 pooled; paired late−early +0.120 [0.028, 0.213]; 13/18 seeds fade. W11c alone has the same mean direction, but its change CI crosses zero.',
    '2. Per-room bits are logged in checkpoints[].rooms[].bits, with slot/born/kind/newborn; no new logging is needed. Match by seed/checkpoint/slot/born; rooms agree across arms.',
    '3. Recency comes from input_rooms plus choices: reconstruct recorded travel/stay plans, exclude corridor moves and sleep, and reset at birth. Recent means an awake stay observation completed in the last 256 decisions; never observed since birth is separate.',
    '4. Newborn = born since previous checkpoint (including this checkpoint). Newborn gap −0.223 versus older −0.004 pooled; paired difference −0.220 [−0.342, −0.097]. W11c newborn contribution −0.0416 is partly offset by older +0.0050.',
    '5. Among rooms observed by both arms, recent +0.008 versus stale −0.002 gives no clear stale penalty (paired stale−recent −0.010 [−0.106, 0.086]); neither-observed rooms favor deep (−0.434). Unequal recency follows which arm visited recently, but does not isolate causation.',
    '6. Correlations are exploratory: pooled bank sleep r=−0.515 (p=.029), deep night share r=−0.447 (p=.063), mean L4 weight r=−0.558 (p=.016; ρ=−0.628, p=.005); total upper-layer weight is weak (r=−0.235). Birth count is always 32. No correlation survives Holm correction across 13 varying features at .05.',
    '7. Group gaps average rooms within each nonempty checkpoint, then checkpoints within seed, then seeds; contributions instead divide by all exam rooms and sum to T_open. CIs use seed-level t intervals; room-checkpoints are repeated observations, not independent samples.',
    '8. Weights are normalized at each checkpoint before averaging; night share means night_sleep_decisions/sleep_decisions. All 36 complete arms match fetched JSON (W11b bank reused from W11); analysis.json contains per-seed/per-room values, counts, CIs, and correlations. Different arm histories/stream positions prevent a causal attribution; W11 diagnosis concerns an unnormalized predecessor. No lives run.',
]
(OUT / 'analysis.md').write_text('\n'.join(lines)+'\n')
print('Verified 36 scored arms / 18 pairs /', len(room_rows), 'matched room-checkpoints; wrote analysis.md and analysis.json.')
