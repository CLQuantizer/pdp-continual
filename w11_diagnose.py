"""Read-only W11 seed-132 diagnostics; run with .venv/bin/python -B.

Principles 2/4: distinguish stream compression from retained room knowledge.
No life code is edited. L remains 4096 even when stopping at decision 2048.
The default asserts the requested reproduction tolerance. --allow-drift records
a failed replay explicitly; --saved-only diagnoses the original scored states.
"""
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CURIO_LR'] = '0.004'
import argparse
import json
import pickle
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
import w11_deep_cortex as w

OUT = Path('results/w11/diagnosis.json')


def threads():
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def diagnostic_scores(cortex, symbols, prev, channels, running=False):
    """Same forward arithmetic as scored deep exam; all heads and time splits.

    running=True changes only initial hidden states (broadcast life state to
    each room); prev remains -1 to isolate the recurrent-state intervention.
    """
    deep = isinstance(cortex, w.DeepCortex)
    banks = cortex.layers if deep else [cortex]
    batch, length = symbols.shape
    ids = torch.cat((prev.clamp(min=0)[:, None], symbols[:, :-1]), 1)
    with torch.no_grad():
        embeds = []
        for bank in banks:
            emb = bank.model.embedding(ids)
            emb[prev < 0, 0] = 0
            embeds.append(emb + bank.channel_emb[channels][:, None, :])
        states = cortex.state if deep else [cortex.state]
        hs = [s[0].expand(batch, -1).clone() if running else
              torch.zeros(batch, w.m7.UNITS, dtype=torch.complex64) for s in states]
        lams = [b.model.lam() for b in banks]
        injections = [torch.complex(e @ b.model.B_re[:, :w.m7.EMB].T,
                                   e @ b.model.B_im[:, :w.m7.EMB].T) for e, b in zip(embeds, banks)]
        steps = []
        calibration_steps = []
        for t in range(length):
            feats, outputs = [], []
            for k, bank in enumerate(banks):
                inj = injections[k][:, t]
                if k:
                    lower = w.normalize(feats[0]) if k == 1 else torch.stack([w.normalize(f) for f in feats]).mean(0)
                    inj = bank.model.inject(torch.cat((embeds[k][:, t], lower), -1))
                hs[k] = lams[k] * hs[k] + inj
                outputs.append(bank.model.logits_from(hs[k]))
                feats.append(w.features(bank.model, hs[k]))
            mixed = (torch.stack(outputs, 1) * cortex.mixer.W[0, :, None]).sum(1) if deep else outputs[0]
            scale = cortex.mixer.W.sum() if deep else 1.
            l1_scale = cortex.mixer.W[0, 0] if deep else 1.
            calibration_steps.append(torch.stack([
                F.cross_entropy(mixed / scale, symbols[:, t], reduction='none').double(),
                F.cross_entropy(outputs[0] * l1_scale, symbols[:, t], reduction='none').double()], -1))
            steps.append(torch.stack([F.cross_entropy(o, symbols[:, t], reduction='none').double()
                                      for o in [mixed] + outputs], -1))
        losses = torch.stack(steps, 1) / w.m7.LOG2
        # Accumulate nats first, as the original scorer does, for exact comparison.
        total = torch.zeros(batch, 1 + len(banks), dtype=torch.float64)
        for step in steps:
            total += step
        return dict(all=(total / w.m7.LOG2 / length).tolist(),
                    calibration=(torch.stack(calibration_steps, 1).mean(1) / w.m7.LOG2).tolist(),
                    first64=losses[:, :64].mean(1).tolist(),
                    after256=losses[:, 256:].mean(1).tolist())


def reference(arm, stop):
    if stop == 2048:
        part = 6 if arm == 'deep_4' else 1
        directory = arm.replace('_', '-') + f'-s132-p{part}'
        with open(f'results/w11/{directory}/{arm}-s132-p{part}.pkl', 'rb') as f:
            saved = pickle.load(f)
        assert saved['state']['t'] == stop
        life = saved['state']['life']
        return dict(checkpoints=saved['state']['records'], preq_bits=life.preq_bits,
                    preq_symbols=life.preq_symbols, choices=saved['state']['choices'],
                    glance_log=life.glance_log, source_hashes=saved['source_hashes'])
    directory = arm.replace('_', '-') + ('-s132-p12' if arm == 'deep_4' else '-s132-p2')
    data = json.loads(Path(f'results/w11/{directory}/{arm}-s132-p{12 if arm == "deep_4" else 2}.json').read_text())
    return dict(data['runs'][0], source_hashes=data['code_sha256'])


def saved_diagnostics(payload):
    """Validate the diagnosis on the actual scored states, independently of rerun drift."""
    saved_results = {}
    reference_groups = {}
    for arm, parts in [('bank_1', [1]), ('deep_4', [3, 6])]:
        saved_results[arm] = []
        probe = None
        for part in parts:
            folder = arm.replace('_', '-') + f'-s132-p{part}'
            with open(f'results/w11/{folder}/{arm}-s132-p{part}.pkl', 'rb') as f:
                saved = pickle.load(f)
            assert saved['source_hashes'] == w.source_hashes()
            s = saved['state']
            life, decision = s['life'], s['t']
            ref_groups = []
            for record in s['records']:
                visits = {}
                for t, channel in enumerate(s['channels'][:record['decision']], 1):
                    if channel not in ('sleep', 'corridor'):
                        visits[channel] = t
                grouped = {}
                for group in ('all', 'recent', 'stale', 'newborn', 'old'):
                    subset = [r for r in record['rooms'] if group == 'all' or
                              (group == 'recent' and visits.get(r['channel'], -10000) > record['decision']-256) or
                              (group == 'stale' and visits.get(r['channel'], -10000) <= record['decision']-256) or
                              (group == 'newborn' and r['newborn']) or (group == 'old' and not r['newborn'])]
                    grouped[group] = dict(n=len(subset), bits=float(np.mean([r['bits'] for r in subset])) if subset else None)
                ref_groups.append(dict(decision=record['decision'], groups=grouped))
            reference_groups[arm] = ref_groups
            cp = s['records'][-1]
            assert cp['decision'] == decision
            last_visit = {}
            for t, channel in enumerate(s['channels'], 1):
                if channel not in ('sleep', 'corridor'):
                    last_visit[life.index[channel]] = t
            wc = life.world.copy()
            slots = w.w6.stream_order(wc, wc.learnable_slots())
            symbols = torch.from_numpy(np.stack([wc.continuation_slot(slot, w.w6.curio.EVAL) for slot in slots]))
            previous = torch.full((len(slots),), -1, dtype=torch.long)
            channels = torch.tensor([life.index[wc.rooms[slot]] for slot in slots], dtype=torch.long)
            params, live = life.cortex.clone_params(), life.cortex.clone_live()
            reset = diagnostic_scores(life.cortex, symbols, previous, channels)
            running = diagnostic_scores(life.cortex, symbols, previous, channels, running=True)
            rooms = []
            for j, room in enumerate(cp['rooms']):
                assert room['slot'] == slots[j]
                visited = last_visit.get(life.index[room['channel']])
                rooms.append(dict(room, recent=visited is not None and decision-256 < visited <= decision,
                    last_observed=visited, heads=reset['all'][j], after256=reset['after256'][j],
                    unit_sum_mixer=reset['calibration'][j][0], l1_at_mixer_scale=reset['calibration'][j][1],
                    running_heads=running['all'][j]))
            assert life.cortex.param_delta(params) == 0 and life.cortex.live_matches(live)
            groups = {}
            for name, subset in [('all', rooms), ('recent', [r for r in rooms if r['recent']]),
                                 ('stale', [r for r in rooms if not r['recent']]),
                                 ('newborn', [r for r in rooms if r['newborn']]),
                                 ('old', [r for r in rooms if not r['newborn']])]:
                groups[name] = dict(n=len(subset), heads=np.mean([r['heads'] for r in subset], axis=0).tolist() if subset else None)
                if subset:
                    groups[name].update(unit_sum_mixer=float(np.mean([r['unit_sum_mixer'] for r in subset])),
                                        l1_at_mixer_scale=float(np.mean([r['l1_at_mixer_scale'] for r in subset])))
            entry = dict(decision=decision, scored_open=cp['open'],
                diagnostic_state_unchanged=True,
                forward_error=abs(float(np.mean(reset['all'], axis=0)[0])-cp['open']),
                weights=w.weights(life.cortex), groups=groups, rooms=rooms,
                first64=np.mean(reset['first64'], axis=0).tolist(),
                after256=np.mean(reset['after256'], axis=0).tolist(),
                running_heads=np.mean(running['all'], axis=0).tolist(),
                preq_bits=life.preq_bits, preq_symbols=life.preq_symbols)
            if probe is not None:
                old_symbols, old_previous, old_channels, old_rooms, old_heads, old_decision = probe
                now = diagnostic_scores(life.cortex, old_symbols, old_previous, old_channels)
                changes = []
                for j, room in enumerate(old_rooms):
                    slot = room['slot']
                    if life.world.born_at[slot] != room['born']:
                        continue
                    channel = life.index[room['channel']]
                    observations = sum(c == room['channel'] for c in s['channels'][old_decision:decision])
                    changes.append(dict(slot=slot, channel=room['channel'], observations=observations,
                        recent=last_visit.get(channel, -10000) > decision-256,
                        before=old_heads[j], after=now['all'][j],
                        delta=(np.asarray(now['all'][j])-np.asarray(old_heads[j])).tolist()))
                entry['fixed_probe_retention'] = dict(from_decision=old_decision,
                    description='Identical symbols and prev=-1, stable room generations only; positive delta is forgetting on this probe.',
                    rooms=changes)
            probe = (symbols, previous, channels, cp['rooms'], reset['all'], decision)
            saved_results[arm].append(entry)
            print('SAVED ' + json.dumps({k:entry[k] for k in ('decision','scored_open','forward_error','weights','groups')}), flush=True)
    payload['scored_state_diagnostics'] = saved_results
    payload['scored_reference_groups'] = reference_groups
    payload['exact_reproduction_required'] = True
    payload['reproduction_passed'] = all(a.get('complete') and a.get('preq_abs_error', float('inf')) <= 1e-9
        and all(c['scored_error'] <= 1e-9 for c in a['checkpoints']) for a in payload.get('arms', {}).values()) if payload.get('arms') else False
    OUT.write_text(json.dumps(payload, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stop', type=int, default=2048, choices=[2048, 4096])
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-decisions', type=int, default=32)
    parser.add_argument('--allow-drift', action='store_true', help='retain and report failed reproduction rather than assert')
    parser.add_argument('--saved-only', action='store_true')
    args = parser.parse_args()
    threads()
    if args.saved_only:
        saved_diagnostics(json.loads(OUT.read_text()) if OUT.exists() else {})
        return
    if args.probe:
        ref = reference('bank_1', 2048)
        original = w.TrackedLife._learn
        counter = [0]
        def probe(life, *a, **kw):
            result = original(life, *a, **kw)
            i = counter[0]
            expected = ref['glance_log'][i]
            actual = life.glance_log[-1]
            print(json.dumps(dict(glance=i, exact=actual == expected,
                bits_error=actual['bits']-expected['bits'], decision=life.world.t+1)), flush=True)
            counter[0] += 1
            return result
        with patch.object(w.m10, '_threads', threads), patch.object(w.TrackedLife, '_learn', probe):
            w.run_life(132, 'bank_1', stop_at=args.probe_decisions)
        return
    payload = dict(seed=132, L=4096, stop=args.stop, threads=2, torch_version=torch.__version__,
                   exact_reproduction_required=True, continue_after_failure=args.allow_drift, units='bits/symbol',
                   groups=dict(recent='last awake room observation at decision d: checkpoint-256 < d <= checkpoint; includes noise observations; never observed is stale',
                               newborn='W6 definition: born after previous checkpoint, including births at this checkpoint',
                               old='all other live learnable rooms'),
                   state='Every exam room resets h to zero in every layer and uses prev=-1; wake carries h and traces across rooms; sleep replay resets all layers but uses the stored glance prev.',
                   arms={})
    original_checkpoint = w.w6.take_checkpoint
    original_learn = w.TrackedLife._learn
    for arm in ('bank_1', 'deep_4'):
        start = time.perf_counter()
        ref = reference(arm, args.stop)
        assert ref['source_hashes'] == w.source_hashes(), 'scored source hashes differ'
        last_visit, checkpoints = {}, []
        last_life = [None]

        def learn(life, symbols, channel, prev, state=None, commit=True):
            if commit and channel < 18:
                last_visit[int(channel)] = int(life.world.t) + 1
            result = original_learn(life, symbols, channel, prev, state, commit)
            if (life.world.t+1) % 128 == 0:
                print(json.dumps(dict(arm=arm, progress=life.world.t+1,
                                      elapsed_s=time.perf_counter()-start)), flush=True)
            return result

        def checkpoint(life, decision, prev, clock):
            last_life[0] = life
            # Save original inputs during the actual clean exam, without another
            # world draw. This wrapper delegates the original scorer unchanged.
            captured = []
            score = w.m7.score_sequences
            def capture(model, channel_emb, symbols, previous, channels):
                captured.append((symbols.clone(), previous.clone(), channels.clone()))
                return score(model, channel_emb, symbols, previous, channels)
            with patch.object(w.m7, 'score_sequences', capture):
                cp = original_checkpoint(life, decision, prev, clock)
            expected = next(c for c in ref['checkpoints'] if c['decision'] == decision)
            error = abs(cp['open'] - expected['open'])
            print(json.dumps(dict(arm=arm, decision=decision, open=cp['open'], scored_error=error,
                                  preq_bits=life.preq_bits, elapsed_s=time.perf_counter()-start)), flush=True)
            if not args.allow_drift:
                assert error <= 1e-9, (arm, decision, error)
                assert cp == expected, 'per-room checkpoint does not reproduce exactly'
            params, live = life.cortex.clone_params(), life.cortex.clone_live()
            rng = torch.get_rng_state().clone()
            symbols, previous, channels = captured[0]
            reset = diagnostic_scores(life.cortex, symbols, previous, channels)
            running = diagnostic_scores(life.cortex, symbols, previous, channels, running=True)
            rooms = []
            for j, room in enumerate(cp['rooms']):
                assert abs(reset['all'][j][0] - room['bits']) <= 1e-9
                channel = life.index[room['channel']]
                visited = last_visit.get(channel)
                rooms.append(dict(room, last_observed=visited,
                    recent=visited is not None and decision-256 < visited <= decision,
                    observed_since_birth=visited is not None and visited > room['born'],
                    heads=reset['all'][j], first64=reset['first64'][j], after256=reset['after256'][j],
                    running_heads=running['all'][j]))
            assert life.cortex.param_delta(params) == 0 and life.cortex.live_matches(live)
            assert torch.equal(rng, torch.get_rng_state())
            groups = {}
            for name, subset in [('all', rooms), ('recent', [r for r in rooms if r['recent']]),
                                 ('stale', [r for r in rooms if not r['recent']]),
                                 ('newborn', [r for r in rooms if r['newborn']]),
                                 ('old', [r for r in rooms if not r['newborn']])]:
                groups[name] = dict(n=len(subset), heads=np.mean([r['heads'] for r in subset], axis=0).tolist() if subset else None)
            checkpoints.append(dict(decision=decision, open=cp['open'], scored_open=expected['open'], scored_error=error,
                preq_bits=life.preq_bits, preq_symbols=life.preq_symbols,
                weights=w.weights(life.cortex), groups=groups, rooms=rooms,
                running_heads=np.mean(running['all'], axis=0).tolist(),
                first64=np.mean(reset['first64'], axis=0).tolist(),
                after256=np.mean(reset['after256'], axis=0).tolist(),
                diagnostic_state_unchanged=True))
            payload['arms'][arm] = dict(checkpoints=checkpoints, complete=False)
            OUT.write_text(json.dumps(payload, indent=2) + '\n')
            return cp

        with patch.object(w.m10, '_threads', threads), patch.object(w.w6, 'take_checkpoint', checkpoint), \
             patch.object(w.TrackedLife, '_learn', learn):
            row = w.run_life(132, arm, L=4096, stop_at=args.stop)
        life = last_life[0]
        if not args.allow_drift:
            assert abs(life.preq_bits-ref['preq_bits']) <= 1e-9
            assert life.preq_symbols == ref['preq_symbols']
            assert life.glance_log == ref['glance_log'], 'glance losses or wake/replay order changed'
        topology = lambda log: [{k:g[k] for k in ('channel','prev','wake','preq','n')} for g in log]
        payload['arms'][arm].update(complete=True, wall_s=time.perf_counter()-start,
            preq_bits=life.preq_bits, preq_symbols=life.preq_symbols,
            preq_bps=life.preq_bits/life.preq_symbols,
            T_open=float(np.mean([c['open'] for c in checkpoints])),
            scored_preq_bits=ref['preq_bits'], scored_preq_symbols=ref['preq_symbols'],
            preq_abs_error=abs(life.preq_bits-ref['preq_bits']),
            glance_log_exact=life.glance_log == ref['glance_log'],
            glance_topology_exact=topology(life.glance_log) == topology(ref['glance_log']))
        OUT.write_text(json.dumps(payload, indent=2) + '\n')
    print('DONE ' + str(OUT), flush=True)


if __name__ == '__main__':
    main()
