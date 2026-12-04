"""Oracle-only audit of saved W11b/c exams. No learners, lives, or network.

Replays the world's source draws along *recorded* actions (including eyelid
glances). This recovers the exact exam continuations, not a new life. Oracle
probabilities never inspect the RNG state or future buffered symbols. Grammar
probabilities marginalize syntax/word choices given the clean source prefix.
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

import numpy as np
import curio
import h20_world
import w4_world
from w6_world import World6

ROOT = Path(__file__).resolve().parent
POINTS = tuple(range(512, 4097, 512))
LATE = POINTS[-3:]
N = curio.EVAL
ARMS = ('bank_1', 'deep_4_norm')


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def entropy(ps):
    return -sum(p * math.log2(p) for p in ps if p > 0)


HB = entropy([.005, .995])
HM = entropy([.98 + .02 / 26] + [.02 / 26] * 25)


class Grammar:
    """Exact character forward filter for h20_world.World.np_/vp/chunk('G').

    Moving the NP branch draw past D changes no distribution. Conditional on
    no adjective, P(relative)=.15/.75=.2 below depth 4; at depth 4 the relative
    branch is suppressed and no-adjective probability is .75. Shared prefixes
    and duplicate words are marginalized, not charged as hidden random draws.
    """
    start = (('np', 0), ('vp', 0), ('end', 0))

    def __init__(self, lex):
        self.lex = lex
        self.dist = {('', self.start, True): 1.}

    @lru_cache(maxsize=None)
    def tokens(self, stack, first):
        (tag, depth), rest = stack[0], stack[1:]
        lead = '' if first else ' '
        if tag == 'end':
            return ((1., '. ', self.start, True),)
        if tag in ('obj', 'rel'):
            q = .6 if tag == 'obj' else (.2 if depth < 4 else 0.)
            pushed = (('np', depth),) + rest if tag == 'obj' else rest
            result = []
            if tag == 'rel' and q:
                result.append((q, lead + 'that', (('vp', depth + 1),) + rest, False))
            elif q:
                result.extend((q*p, text, ns, f) for p, text, ns, f in self.tokens(pushed, first))
            result.extend(((1-q)*p, text, ns, f) for p, text, ns, f in self.tokens(rest, first))
            return tuple(result)
        if tag == 'np':
            options = [(1., 'D', (('tail', depth),) + rest)]
        elif tag == 'vp':
            options = [(1., 'V', (('obj', depth),) + rest)]
        elif tag == 'tail':
            options = [(.25, 'A', (('noun', depth),) + rest),
                       (.75, 'N', (('rel', depth),) + rest)]
        elif tag == 'noun':
            options = [(1., 'N', rest)]
        else:
            raise AssertionError(tag)
        return tuple((q / len(self.lex[k]), lead + word, ns, False)
                     for q, k, ns in options for word in self.lex[k])

    def advance(self, text, score=False):
        total_h = total_log = 0.
        for actual in text:
            by_char = defaultdict(lambda: defaultdict(float))
            for (suffix, stack, first), weight in self.dist.items():
                options = ((1., suffix, stack, first),) if suffix else self.tokens(stack, first)
                for p, token, ns, f in options:
                    by_char[token[0]][(token[1:], ns, f)] += weight * p
            ps = {c: sum(states.values()) for c, states in by_char.items()}
            assert abs(sum(ps.values()) - 1) < 1e-10
            assert ps.get(actual, 0.) > 0, (actual, ps)
            if score:
                total_h += entropy(ps.values())
                total_log -= math.log2(ps[actual])
            self.dist = {s: p / ps[actual] for s, p in by_char[actual].items()}
        return total_h / len(text), total_log / len(text)

    def expected_block(self):
        """H(next 2048 characters | clean prefix), summing *all* futures.

        Determinize the character grammar into predictive distributions, then
        apply the finite-horizon entropy recurrence H_n(s)=H_1(s)+P H_(n-1).
        Reachable posterior weights are small rationals; rational canonical keys
        avoid creating duplicate states through floating point roundoff.
        """
        def canonical(dist):
            return tuple(sorted((state, Fraction(p).limit_denominator(10**8))
                                for state, p in dist.items() if p > 1e-14))

        if not hasattr(self, 'block_graph'):
            initial = canonical({('', self.start, True): 1.})
            states, ids, edges, hs = [initial], {initial: 0}, [], []
            i = 0
            while i < len(states):
                assert len(states) < 20000, 'unexpectedly large grammar automaton'
                by_char = defaultdict(lambda: defaultdict(float))
                for (suffix, stack, first), weight in states[i]:
                    options = ((1., suffix, stack, first),) if suffix else self.tokens(stack, first)
                    for p, token, ns, f in options:
                        by_char[token[0]][(token[1:], ns, f)] += float(weight)*p
                ps = {c: sum(ss.values()) for c, ss in by_char.items()}
                assert abs(sum(ps.values())-1) < 1e-10
                hs.append(entropy(ps.values()))
                for c, ss in by_char.items():
                    key = canonical({s: p/ps[c] for s, p in ss.items()})
                    if key not in ids:
                        ids[key] = len(states)
                        states.append(key)
                    edges.append((i, ids[key], ps[c]))
                i += 1
            src = np.array([e[0] for e in edges])
            dst = np.array([e[1] for e in edges])
            prob = np.array([e[2] for e in edges])
            h = np.array(hs)
            value = np.zeros(len(states))
            for _ in range(N):
                value = h + np.bincount(src, weights=prob*value[dst], minlength=len(states))
            self.block_graph = (ids, value/N)
        ids, values = self.block_graph
        return float(values[ids[canonical(self.dist)]])


def grammar_rate(lex):
    # Exact H(sentence)/E[length] when seeded words/categories are distinct.
    # The actual forward filter above does not need this distinctness assumption.
    words = sum(lex.values(), []) + ['that']
    unambiguous = len(set(words)) == len(words)
    lens = {k: mean(list(map(len, v))) for k, v in lex.items()}
    hp = lp = None
    for d in range(4, -1, -1):
        hn = math.log2(3) + math.log2(6) + .25*math.log2(3)
        ln = lens['D'] + 1 + lens['N'] + .25*(lens['A'] + 1)
        if d == 4:
            hn += entropy([.25, .75])
        else:
            hn += entropy([.6, .25, .15]) + .15*hp
            ln += .15*(6 + lp)
        hp = math.log2(5) + entropy([.6, .4]) + .6*hn
        lp = lens['V'] + .6*(1 + ln)
    return dict(bps=(hn + hp)/(ln + 1 + lp + 2),
                sentence_entropy=hn+hp, sentence_expected_length=ln+1+lp+2,
                unambiguous_lexicon=unambiguous)


def source(world, slot):
    src = world.source[slot]
    if src is not None:
        return src['world']
    _, side = w4_world.split_learnable(world.rooms[slot])
    return world._world_for(side)


def stream_order(world):
    slots = world.learnable_slots()
    return (sorted((s for s in slots if world.source[s] is None),
                   key=lambda s: w4_world.LEARN14.index(world.rooms[s])) +
            sorted(s for s in slots if world.source[s] is not None))


def replay(run, cohort):
    """Only source generation; policies and all model code are never imported."""
    world = World6(run['seed'], 128)
    filters, consumed, plan = {}, defaultdict(int), []
    choices = {v['t']: v['target'] for v in run['choices']}
    checkpoints = {v['decision']: v for v in run['checkpoints']}
    rows = []
    pos = awake_learnable_stays = 0
    for v in run['input_rooms']:
        t = v['t']
        assert v['slot'] == world.room == pos
        assert v['kind'] == world.kind[pos]
        stay = bool(v['asleep'])  # W11 pressure_retina eyelid advances the source.
        if not stay:
            if t in choices:
                assert not plan
                plan = w4_world.shortest(pos, choices[t], 18) + ['stay']*8
            action = plan.pop(0)
            stay = action == 'stay'
            if not stay:
                pos = (pos + (1 if action == 'right' else -1)) % 18
                world.room = pos
        if stay:
            awake_learnable_stays += not v['asleep'] and world.is_learnable(pos)
            key = (pos, world.born_at[pos])
            if world.kind[pos] == 'G' and key not in filters:
                filters[key] = Grammar(source(world, pos).lex)
            symbols = world.glance_slot(pos)
            if world.kind[pos] == 'G':
                filters[key].advance(''.join(h20_world.ALPHA[x] for x in symbols))
            consumed[key] += len(symbols)
        world.maybe_birth(t+1)
        if t+1 not in checkpoints:
            continue
        cp = checkpoints[t+1]
        saved = {r['slot']: r for r in cp['rooms']}
        assert set(saved) == set(world.learnable_slots())
        wc = world.copy()
        for slot in stream_order(wc):
            room = saved[slot]
            kind, born = wc.kind[slot], wc.born_at[slot]
            assert (room['kind'], room['born']) == (kind, born)
            key = (slot, born)
            seq = wc.continuation_slot(slot, N)
            assert len(seq) == N == 2048 and consumed[key] % 64 == 0
            text = ''.join(h20_world.ALPHA[x] for x in seq)
            extra = {}
            if kind == 'G':
                g = filters.get(key)
                if g is None:
                    g = Grammar(source(world, slot).lex)
                    filters[key] = g
                floor = g.expected_block()
                # Copy just the filter distribution; cache transitions on original.
                dist = g.dist.copy()
                path_entropy, logloss = g.advance(text, score=True)
                g.dist = dist
                rate = grammar_rate(source(world, slot).lex)
                extra = dict(grammar_rate=rate, oracle_realized_logloss_bps=logloss,
                             oracle_path_conditional_entropy_bps=path_entropy,
                             grammar_predictive_states=len(g.block_graph[0]))
                rate_bps = rate['bps']
            elif kind.startswith('E'):
                # All source reads are multiples of 64: exams start on row boundaries.
                # 64 rows, 31 cells and a deterministic newline per row. The first
                # ever row is uniform, otherwise its predecessor is in the prefix.
                cells = (N // 32) * 31
                first = 31 if consumed[key] == 0 else 0
                floor = (first + (cells-first)*HB)/N
                rate_bps = 31/32*HB
                extra = dict(uniform_initial_cells=first, noisy_cells=cells-first)
            elif kind.startswith('M'):
                floor = rate_bps = HM
            elif kind.startswith('C'):
                floor = rate_bps = 0.
            else:
                raise AssertionError(kind)
            rows.append(dict(cohort=cohort, seed=run['seed'], cortex=run['cortex'],
                             decision=t+1, slot=slot, born=born, age=t+1-born,
                             kind=kind, newborn=bool(room['newborn']),
                             clean_prefix_symbols=consumed[key], exam_symbols=N,
                             exam_sha256=hashlib.sha256(text.encode()).hexdigest(),
                             bits=room['bits'], floor_bps=floor,
                             entropy_rate_bps=rate_bps, excess_bps=room['bits']-floor,
                             **extra))
        assert abs(mean([r['bits'] for r in cp['rooms']])-cp['open']) < 1e-12
    assert world.birth_log == run['birth_log']
    assert awake_learnable_stays * curio.B == run['preq_symbols']
    return rows


def aggregate(rows, group, points=LATE):
    selected = [r for r in rows if r['decision'] in points and
                (r['age'] >= 512 if group == 'old' else r['newborn'])]
    seeds = sorted({r['seed'] for r in rows})
    result = {}
    for arm in ARMS:
        per_seed = []
        for seed in seeds:
            per_cp = []
            for cp in points:
                rr = [r for r in selected if r['cortex'] == arm and r['seed'] == seed and r['decision'] == cp]
                if rr:
                    per_cp.append(dict(decision=cp, rooms=len(rr),
                        bits=mean([r['bits'] for r in rr]), floor_bps=mean([r['floor_bps'] for r in rr]),
                        excess_bps=mean([r['excess_bps'] for r in rr])))
            assert per_cp
            per_seed.append(dict(seed=seed, checkpoints=per_cp,
                **{k: mean([v[k] for v in per_cp]) for k in ('bits', 'floor_bps', 'excess_bps')}))
        result[arm] = dict(n_seeds=len(seeds), room_checkpoints=sum(v['rooms'] for s in per_seed for v in s['checkpoints']),
                          per_seed=per_seed,
                          **{k: mean([v[k] for v in per_seed]) for k in ('bits', 'floor_bps', 'excess_bps')},
                          seeds_within_005=sum(abs(v['excess_bps']) <= .05 for v in per_seed))
    return result


def main():
    rows, sources = [], []
    for cohort, seeds in [('w11b', range(132, 138)), ('w11c', range(144, 156))]:
        doc = json.loads((ROOT/f'results/{cohort}/results.json').read_text())
        index = {(r['seed'], r['cortex']): r for r in doc['runs']}
        for seed in seeds:
            matched = []
            for arm in ARMS:
                run = index[seed, arm]
                origin = 'w11' if cohort == 'w11b' and arm == 'bank_1' else cohort
                part = 2 if arm == 'bank_1' else 8
                path = ROOT/f'results/{origin}/{arm.replace("_", "-")}-s{seed}-p{part}/{arm}-s{seed}-p{part}.json'
                fetched = json.loads(path.read_text())['runs'][0]
                for field in ('checkpoints', 'input_rooms', 'choices', 'birth_log'):
                    assert fetched[field] == run[field], (path, field)
                assert run['complete'] and run['L'] == 4096
                assert [v['decision'] for v in run['checkpoints']] == list(POINTS)
                got = replay(run, cohort)
                matched.append({(r['decision'], r['slot'], r['born']): r for r in got})
                rows.extend(got)
                sources.append(str(path.relative_to(ROOT)))
                print(f'{cohort} seed {seed} {arm}: {len(got)} saved room exams', flush=True)
            assert matched[0].keys() == matched[1].keys()
            for key in matched[0]:
                a, b = matched[0][key], matched[1][key]
                assert (a['kind'], a['newborn'], a['age']) == (b['kind'], b['newborn'], b['age'])
    groups = {g: aggregate(rows, g) for g in ('old', 'newborn')}
    no_headroom = all(abs(groups['old'][a]['excess_bps']) <= .05 for a in ARMS)
    floors = {}
    for kind in h20_world.PROCS:
        rr = [r for r in rows if r['kind'] == kind]
        floors[kind] = dict(exam_floor_mean=mean([r['floor_bps'] for r in rr]),
                            exam_floor_min=min(r['floor_bps'] for r in rr),
                            exam_floor_max=max(r['floor_bps'] for r in rr),
                            entropy_rate_mean=mean([r['entropy_rate_bps'] for r in rr]),
                            room_exams=len(rr))
    floors['N'] = dict(exam_floor_mean=math.log2(len(h20_world.ALPHA)), scored=False)
    floors['Z'] = dict(exam_floor_mean=0., scored=False)
    payload = dict(principle='2: improve the compressor; check oracle headroom before setting a bar',
        seeds=list(range(132, 138))+list(range(144, 156)), sources=sources,
        exam_length=N, last_three_checkpoints=list(LATE), floors_by_kind=floors,
        groups=groups, no_headroom=no_headroom, per_room=rows,
        by_checkpoint={str(cp): {g: aggregate(rows, g, (cp,)) for g in groups} for cp in LATE},
        early={g: aggregate(rows, g, POINTS[:4]) for g in groups},
        methodology=dict(
            oracle='True seeded rule/lexicon/motif/counter phase and full preceding clean source prefix; no RNG/future-buffer knowledge. No parameter or store charge for the oracle.',
            finite_floor='H(X_1:2048 | true rule, preceding clean source prefix)/2048. Grammar uses finite-state dynamic programming summing all future strings, not realized -log p or pathwise conditional entropy. Both latter diagnostics are also supplied.',
            grammar='Exact character forward filter marginalizing lexical/parse ambiguity, determinized with rational posterior keys; finite-horizon entropy via H_n=H_1+P H_(n-1). Per-room H(sentence)/E[length] also supplied where lexicon is unambiguous. No Monte Carlo or fitted oracle.',
            ca='31/32 h2(.005), with first 31 cells charged 1 bit each only when the stream has no preceding row; newlines cost zero.',
            motif='Distribution (.98+.02/26, .02/26 repeated 25); redraws can equal the original letter.',
            groups='Old age >=512 decisions. Newborn is saved born-since-previous-checkpoint flag. Equality at age512 belongs to old only.',
            weighting='Rooms equally within nonempty checkpoint/group, checkpoints equally within seed, seeds equally (18); matched room identities but arm-specific continuations/floors.',
            caveat='Oracle conditions on clean history including eyelid glances, giving a generous achievable-rule ceiling; cortex exams start with reset recurrent state. Observational data cannot prove a learning stall.',
            source_reconstruction='Saved actions only; includes asleep eyelid stay draws, source buffers, births after decisions, native-then-newborn exam order. No cortex/policy/life run.'))
    out = ROOT/'results/w11'
    (out/'headroom.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    write_report(payload)


def write_report(payload):
    out = ROOT/'results/w11'
    groups, floors = payload['groups'], payload['floors_by_kind']
    no_headroom = payload['no_headroom']
    old, newborn = groups['old'], groups['newborn']
    early = payload['early']['old']
    lines = [
        f'Old rooms retain headroom: bank_1 {old["bank_1"]["excess_bps"]:.6f}, deep_4_norm {old["deep_4_norm"]["excess_bps"]:.6f} bits/symbol above the oracle (0.05 criterion: {"no headroom" if no_headroom else "not met"}).',
        '18 seeds, saved W11b/W11c arms (W11 bank reference); late = 3072/3584/4096; old age ≥512 decisions; newborn = born since preceding checkpoint.',
        'Means: rooms within checkpoint, checkpoints within seed, then seeds; per-seed columns below are late excess bits/symbol.',
        'Oracle = true seeded rule + preceding clean source prefix, never future RNG; floor is H(next 2048 clean symbols | rule, prefix)/2048 at the exact exam position.',
        f'Floors: C1/C7=0; M7/M37={HM:.6f}; E30/E110={31/32*HB:.6f} (+{31*(1-HB)/N:.6f} for an unseen initial row); N=log₂41={math.log2(41):.6f}; Z=0 (N/Z excluded from T_open).',
        f'G uses exact character-grammar filtering and finite-horizon entropy DP (depth-4 branch collapse, shared word prefixes); exam floors {floors["G"]["exam_floor_min"]:.6f}–{floors["G"]["exam_floor_max"]:.6f}; entropy rates also in JSON.',
        f'Old-room excess falls early→late: bank {early["bank_1"]["excess_bps"]:.3f}→{old["bank_1"]["excess_bps"]:.3f}, deep {early["deep_4_norm"]["excess_bps"]:.3f}→{old["deep_4_norm"]["excess_bps"]:.3f}; floor saturation is ruled out, but a learning stall is not established (changing rooms/histories).',
        'No new lives or learning; JSON includes all room floors/excesses, checkpoint and per-seed aggregates, source paths and assumptions.',
        '', '| Seed/statistic | Old bank_1 | Old deep_4_norm | Newborn bank_1 | Newborn deep_4_norm |',
        '|---|---:|---:|---:|---:|']
    for seed in payload['seeds']:
        values = [next(s['excess_bps'] for s in groups[g][a]['per_seed'] if s['seed'] == seed)
                  for g in groups for a in ARMS]
        lines.append('| '+str(seed)+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    for label, field in [('Mean excess', 'excess_bps'), ('Mean exam bits', 'bits'), ('Mean floor', 'floor_bps'), ('Room-checkpoints', 'room_checkpoints')]:
        vals = [groups[g][a][field] for g in groups for a in ARMS]
        lines.append('| '+label+' | '+' | '.join(str(v) if field == 'room_checkpoints' else f'{v:.6f}' for v in vals)+' |')
    for cp in LATE:
        vals = [payload['by_checkpoint'][str(cp)][g][a]['excess_bps'] for g in groups for a in ARMS]
        lines.append('| Checkpoint '+str(cp)+' excess | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    (out/'headroom.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
