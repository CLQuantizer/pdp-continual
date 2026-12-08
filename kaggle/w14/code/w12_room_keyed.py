"""W12: room-keyed readouts and between-visit forgetting (principles 2 and 4).

W11b world/controller/traces/replay unchanged. Rank-eight real adapters act on
[Re(h), Im(h)], the shared readout's linear input. Separate per-slot Adam clocks
prevent momentum updates in absent rooms. A=0; B uses a private RNG, std .02.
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
    if os.environ.get('_W12_MAIN') != '1':
        os.environ['_W12_MAIN'] = '1'
        os.execv(sys.executable, [sys.executable] + sys.argv)
import argparse
import contextlib
import hashlib
import json
import math
import pickle
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from typing import List
import numpy as np
import torch
from torch import nn
import w11b_norm as norm
import w11_deep_cortex as w

m10, w6_world, w9, retina = w.m10, w.w6_world, w.w9, w.retina
m7, m8, w4, w6 = w.m7, w.m8, w.w4, w.w6
DayNightWorld, RetinaPressure = w.DayNightWorld, w.RetinaPressure
eyelid_checksum, eyelid_glance = w.eyelid_checksum, w.eyelid_glance
random_sleep_mask, night, dump = w.random_sleep_mask, w.night, w.dump
weights = norm.raw_weights
ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(156,164))
CORTICES = ('deep_norm','deep_norm_keyed')
L_SCORE, PERIOD = 4096, 128
DATASET = 'ezzzzzx/pdp-code-w12'
CODE_FILES = tuple(dict.fromkeys(('w12_room_keyed.py','w11_headroom.py') + norm.CODE_FILES))
BASE_DEEP = w.DeepCortex
RANK = 8
FORGETTING_SYMBOLS = 256
PART_MARGIN = 1.5


@torch.jit.script
def grouped_adapter(h: torch.Tensor, indices: List[torch.Tensor],
                    bs: List[torch.Tensor], aa: List[torch.Tensor], width: int):
    # Keep each room's original GEMM shape and operation order (including
    # singleton GEMV). A batched GEMM changes rounding on singleton rooms.
    z = torch.cat((h.real, h.imag), -1)
    extra = torch.zeros((h.size(0), width), dtype=z.dtype, device=z.device)
    for i in range(len(indices)):
        idx = indices[i]
        extra.index_copy_(0, idx, (z.index_select(0, idx) @ bs[i]) @ aa[i])
    return extra


def source_hashes():
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in CODE_FILES}


class Adapter(nn.Module):
    def __init__(self, layer, slot):
        super().__init__()
        g = torch.Generator().manual_seed(120000 + 100*layer + slot)
        self.A = nn.Parameter(torch.zeros(len(m7.ALPHA), RANK))
        self.B = nn.Parameter(torch.randn(RANK, 2*m7.UNITS, generator=g)*.02)
        self.initial_B = self.B.detach().clone()
        self.opt = torch.optim.Adam(self.parameters(), lr=m7.LR)

    def forward(self, h):
        z = torch.cat((h.real,h.imag),-1)
        return (z @ self.B.T) @ self.A.T

    @torch.no_grad()
    def reset(self):
        self.A.zero_()
        self.B.copy_(self.initial_B)
        self.opt.state.clear()
        self.opt.zero_grad(set_to_none=True)


class KeyedCortex(BASE_DEEP):
    def __init__(self, *args, frozen=False, audit=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapters = [[Adapter(k,c) for c in range(w4.N_CH)] for k in range(self.depth)]
        self.channel_to_slot = list(range(w4.N_CH))
        self.frozen = frozen
        if frozen:
            for layer in self.adapters:
                for adapter in layer:
                    adapter.requires_grad_(False)
        self.audit = audit
        self.adapter_audit = []

    def adapter_checksums(self):
        return [hashlib.sha256(b''.join(p.detach().numpy().tobytes()
                for layer in self.adapters for p in layer[c].parameters())).hexdigest()
                for c in range(w4.N_CH)]

    def reset_slot(self, slot):
        for layer in self.adapters:
            layer[slot].reset()

    @contextlib.contextmanager
    def readout(self, channels):
        if self.frozen:
            yield
            return
        # Routing is constant throughout a scoring sequence, not per symbol.
        if not isinstance(channels, int):
            groups = [(self.channel_to_slot[c], torch.where(channels == c)[0])
                      for c in torch.unique(channels).tolist()]
        with contextlib.ExitStack() as stack:
            for bank, layer in zip(self.layers,self.adapters):
                original = bank.model.logits_from
                if isinstance(channels, int) or len(groups) == 1:
                    slot = self.channel_to_slot[channels] if isinstance(channels, int) else groups[0][0]
                    adapter = layer[slot]
                    def logits(h, original=original, adapter=adapter):
                        return original(h) + adapter(h)
                else:
                    indices = [idx for _, idx in groups]
                    bs = [layer[slot].B.T for slot, _ in groups]
                    aa = [layer[slot].A.T for slot, _ in groups]
                    def logits(h, original=original, indices=indices, bs=bs, aa=aa):
                        return original(h) + grouped_adapter(h, indices, bs, aa, len(m7.ALPHA))
                stack.enter_context(patch.object(bank.model,'logits_from',logits))
            yield

    def learn_glance(self, symbols, channel, prev, state=None, commit=True):
        channel = int(channel)
        slot = self.channel_to_slot[channel]
        before = self.adapter_checksums() if self.audit else None
        for layer in self.adapters:
            layer[slot].opt.zero_grad(set_to_none=True)
        with self.readout(channel):
            bits = super().learn_glance(symbols,channel,prev,state,commit)
        if not self.frozen:
            for layer in self.adapters:
                a = layer[slot]
                for p in a.parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    p.grad.mul_(1./len(symbols))
                nn.utils.clip_grad_norm_(list(a.parameters()),m7.CLIP)
                a.opt.step()
        if self.audit:
            after = self.adapter_checksums()
            changed = [c for c,(a,b) in enumerate(zip(before,after)) if a != b]
            assert set(changed) <= {slot}
            self.adapter_audit.append(dict(channel=channel,slot=slot,wake=bool(commit),changed=changed,
                                          before=before,after=after))
        return bits

    def score_sequences(self,symbols,prev,channels,return_steps=False):
        with self.readout(channels):
            return super().score_sequences(symbols,prev,channels,return_steps)

    def clone_params(self):
        return super().clone_params() + [p.detach().clone() for layer in self.adapters
                                         for a in layer for p in a.parameters()]


class TrackedLife(w.TrackedLife):
    # Class settings are fixed by run_life, and copied into each persisted life.
    logging = True
    keyed = False
    frozen = False
    audit = False
    def __init__(self,*args,cortex=None,depth=None,**kwargs):
        def make(n_ch,model_seed):
            if self.keyed:
                return KeyedCortex(n_ch,model_seed,depth=depth or 4,frozen=self.frozen,audit=self.audit)
            return BASE_DEEP(n_ch,model_seed,depth=depth or 4)
        with patch.object(w4,'WideCortex',make):
            w6.OpenLife.__init__(self,*args,**kwargs)
        self.glance_log = []
        if isinstance(self.cortex,KeyedCortex):
            self.cortex.channel_to_slot = [self.world.rooms.index(name) for name in self.names] + [18]
            assert sorted(self.cortex.channel_to_slot)==list(range(19))
        self.forgetting_enabled = self.logging
        self.visit_rows = []
        self.pending_exams = {}
        self.active_visit = None
        self.other_counter = 0
        self.exam_wall_s = 0.
        self.reset_log = []

    def exam_bits(self, symbols, slot):
        tick = time.perf_counter()
        channels = torch.tensor([self.index[self.world.rooms[slot]]])
        bits = self.cortex.score_sequences(torch.as_tensor(symbols)[None,:],torch.tensor([-1]),channels)
        value = float(bits[0])/len(symbols)
        assert math.isfinite(value)
        self.exam_wall_s += time.perf_counter()-tick
        return value

    def begin_room(self, t, slot):
        key = (slot,self.world.born_at[slot])
        if self.active_visit is not None and self.active_visit['key'] == key:
            return
        self.end_room(t)
        if self.forgetting_enabled and key in self.pending_exams:
            symbols, row, counter = self.pending_exams.pop(key)
            row.update(before_next_t=t,before_next_bits=self.exam_bits(symbols,slot),
                       other_room_decisions=self.other_counter-counter,gap_decisions=t-row['end_t'])
            row['forgetting_bps'] = row['before_next_bits']-row['end_bits']
        self.active_visit = dict(key=key,start=t)

    def end_room(self, t):
        visit = self.active_visit
        if visit is None:
            return
        self.active_visit = None
        slot,born = visit['key']
        if not self.forgetting_enabled or self.world.born_at[slot] != born or t-born < 512 or not self.world.is_learnable(slot):
            return
        # Canonical T_open order matters for native rooms sharing an RNG.
        wc = self.world.copy()
        for s in w6.stream_order(wc,wc.learnable_slots()):
            symbols = wc.continuation_slot(s,2048)
            if s == slot:
                break
        symbols = symbols[:FORGETTING_SYMBOLS]
        row = dict(slot=slot,born=born,kind=wc.kind[slot],start_t=visit['start'],end_t=t,
                   age=t-born,end_bits=self.exam_bits(symbols,slot),exam_symbols=FORGETTING_SYMBOLS,
                   exam_sha256=hashlib.sha256(symbols.tobytes()).hexdigest(),
                   before_next_t=None,before_next_bits=None,other_room_decisions=None,
                   gap_decisions=None,forgetting_bps=None)
        self.visit_rows.append(row)
        self.pending_exams[visit['key']] = (symbols.copy(),row,self.other_counter)

    def birth(self,event):
        if event is None:
            return
        slot = event['slot']
        if self.active_visit and self.active_visit['key'][0] == slot:
            self.active_visit = None
        for key in list(self.pending_exams):
            if key[0] == slot:
                del self.pending_exams[key]
        if isinstance(self.cortex,KeyedCortex):
            channel = self.index[self.world.rooms[slot]]
            self.cortex.reset_slot(slot)
            assert all(torch.count_nonzero(layer[slot].A)==0 and
                       torch.equal(layer[slot].B,layer[slot].initial_B) and
                       not layer[slot].opt.state for layer in self.cortex.adapters)
            self.reset_log.append(dict(**event,channel=channel,zero=True))
            # Reset changes scores of existing exam-store glances in this slot.
            if not self.cortex.frozen:
                self._rescore()


# W11 loop, with explicit visit/birth hooks; all controller operations retain order.
def _run_life(seed, cortex, L=L_SCORE, night_enabled=True, trace=False, check_eyelid=False,
              depth=None, checkpoint=None, resume=None, stop_at=None):
    arm = 'pressure_retina' 
    if cortex not in CORTICES:
        raise ValueError(arm)
    m10._threads()
    start = time.perf_counter()
    world = DayNightWorld(seed, night_enabled)
    names = list(m10.IDENTITIES)
    index = {name: i for i, name in enumerate(names)}
    life = TrackedLife(seed, world, names, index, m10.N_RING, w4.N_CH, list(m10.w4_world.LEARN14), cortex=cortex, depth=depth)
    rng = np.random.default_rng(1_000 + seed)
    choice_rng = np.random.default_rng(10_000 + seed)
    values, counts, last_end = [0.] * 18, [0] * 18, [None] * 18
    v_max = None
    unvisited = set(range(18))
    plan, target, total, n_dec = [], None, 0., 0
    visit_pending = None
    channels, records, traces, sleep_visits = [], [], [], []
    points = set(w6.checkpoints_of(L))
    clock = {'eval': 0.}
    prev_cp = 0
    controller = RetinaPressure()
    eyelid_checks, input_bits = [], []
    random_mask, random_starts = random_sleep_mask(seed, L)
    input_rooms, choices = [], []
    sleep_left, t = 0, 0
    snap, checked = None, False
    sleep_learned = 0

    mixer_history, mixer_sum, mixer_n = [], np.zeros(len(weights(life.cortex))), 0
    previous_wall = 0.
    if resume is not None:
        with Path(resume).open('rb') as f:
            saved = pickle.load(f)
        assert saved['source_hashes'] == source_hashes()
        assert saved['config'] == (seed, cortex, L, night_enabled, depth)
        world = saved['state']['world']
        names = saved['state']['names']
        index = saved['state']['index']
        life = saved['state']['life']
        rng = saved['state']['rng']
        choice_rng = saved['state']['choice_rng']
        values = saved['state']['values']
        counts = saved['state']['counts']
        last_end = saved['state']['last_end']
        v_max = saved['state']['v_max']
        unvisited = saved['state']['unvisited']
        plan = saved['state']['plan']
        target = saved['state']['target']
        total = saved['state']['total']
        n_dec = saved['state']['n_dec']
        visit_pending = saved['state']['visit_pending']
        channels = saved['state']['channels']
        records = saved['state']['records']
        traces = saved['state']['traces']
        sleep_visits = saved['state']['sleep_visits']
        points = saved['state']['points']
        clock = saved['state']['clock']
        prev_cp = saved['state']['prev_cp']
        controller = saved['state']['controller']
        eyelid_checks = saved['state']['eyelid_checks']
        input_bits = saved['state']['input_bits']
        random_mask = saved['state']['random_mask']
        random_starts = saved['state']['random_starts']
        input_rooms = saved['state']['input_rooms']
        choices = saved['state']['choices']
        sleep_left = saved['state']['sleep_left']
        t = saved['state']['t']
        snap = saved['state']['snap']
        checked = saved['state']['checked']
        sleep_learned = saved['state']['sleep_learned']
        mixer_history = saved['state']['mixer_history']
        mixer_sum = saved['state']['mixer_sum']
        mixer_n = saved['state']['mixer_n']
        previous_wall = saved['state']['previous_wall']
        torch.set_rng_state(saved['torch_rng'])
    limit = L if stop_at is None else int(stop_at)
    assert t <= limit <= L

    def finish_room():
        nonlocal v_max, visit_pending
        if n_dec:
            reward = total / n_dec
            m7.ema(values, counts, target, reward)
            v_max = reward if v_max is None else max(v_max, reward)
            last_end[target] = t
            visit_pending = w4._close_visit(life, visit_pending)

    while t < limit:
        mixer_sum += np.asarray(weights(life.cortex))
        mixer_n += 1
        if sleep_left == 0:
            want = (controller.wants_sleep() if arm == 'pressure_retina' else
                    t in random_starts if arm == 'fixed_random' else
                    night(t) if arm == 'fixed_night' else False)
            if want:
                life.end_room(t)
                sleep_left = min(8, L - t)
                sleep_visits.append({'t': t, 'length': sleep_left})
                visit_pending = w4._close_visit(life, visit_pending)
                if not checked:
                    snap = life.begin_sleep_visit()
                    sleep_learned = 0
        sleeping = sleep_left > 0
        # Trace reports controller state BEFORE this decision and AFTER selection.
        if trace and 180 <= t <= 260:
            rec = dict(t=t, night=int(night(t)), S=controller.S, r_bar=controller.w,
                       m_t=controller.m, asleep=int(sleeping), forced=int(controller.forced))
            traces.append(rec)
            print('TRACE ' + json.dumps(rec), flush=True)
        input_rooms.append(dict(t=t, slot=world.room, kind=world.kind[world.room], asleep=int(sleeping)))
        if sleeping:
            world.t = t
            control_state = (values, counts, last_end, v_max, unvisited, plan, target,
                             total, n_dec, visit_pending, choice_rng)
            before_hash = eyelid_checksum(life, controller, control_state) if check_eyelid else None
            signal = eyelid_glance(world, life, controller, index, rng) if arm == 'pressure_retina' else None
            if check_eyelid:
                after_hash = eyelid_checksum(life, controller, control_state)
                assert before_hash == after_hash, 'eyelid changed learner/controller state'
                eyelid_checks.append(dict(t=t, before=before_hash, after=after_hash, intact=True))
            sleep_learned += int(life.sleep_decision())
            channels.append('sleep')
            controller.update(True)
            sleep_left -= 1
            if sleep_left == 0 and snap is not None:
                delta = life.end_sleep_visit(snap)
                if sleep_learned and delta <= 0:
                    raise RuntimeError('sleep learned without changing parameters')
                snap, checked = None, True
        else:
            if not plan:
                target, _, _ = m8.choose_room(world.room, unvisited, values, counts,
                                             last_end, v_max, t, world.rooms, choice_rng, True)
                choices.append(dict(t=t, target=target))
                plan = m10.w4_world.shortest(world.room, target, 18) + ['stay'] * 8
                total, n_dec = 0., 0
            action = plan.pop(0)
            world.t = t
            if action == 'stay':
                life.begin_room(t,world.room)
                life.other_counter += 1
            else:
                life.end_room(t)
            learnable_stay = action == 'stay' and world.is_learnable(world.room)
            _, channel, symbols = world.step(action, rng)
            signal = retina.retina_bits(symbols)
            life.count_preq = learnable_stay
            total += m8._progress_decision(life, symbols, channel, world.rooms[target])
            life.count_preq = False
            n_dec += 1
            controller.update(False, signal)
            if channel != 'corridor':
                visit_pending = channel
            channels.append(channel)
        input_bits.append(dict(t=t, r=signal, r_bar=controller.w,
                               m_t=controller.m, S=controller.S, asleep=int(sleeping),
                               forced=int(controller.forced)))
        t += 1
        if t % 512 == 0:
            mixer_history.append(dict(decision=t, mean_weights=(mixer_sum / mixer_n).tolist(),
                                      weights=weights(life.cortex)))
            mixer_sum[:] = 0
            mixer_n = 0
        # Last room decision is complete: close before births/checkpoint work.
        if not sleeping and not plan:
            life.end_room(t)
        if t%PERIOD==0 and life.active_visit is not None:
            # Log the last visit of a dying generation before its source vanishes.
            predicted=world.copy().maybe_birth(t)
            if predicted and life.active_visit['key'][0]==predicted['slot']:
                life.end_room(t)
        life.birth(world.maybe_birth(t))
        if os.environ.get('W12_SMOKE_PROGRESS') and t%128==0:
            print(f'SMOKE {cortex} decision {t}',flush=True)
        if t in points:
            records.append(w6.take_checkpoint(life, t, prev_cp, clock))
            prev_cp = t
        if not sleeping and not plan:
            finish_room()
            n_dec = 0
    if t == L:
        life.end_room(t)
    segment_wall = time.perf_counter() - start
    previous_wall += segment_wall
    if checkpoint is not None:
        state = {'world': world, 'names': names, 'index': index, 'life': life, 'rng': rng, 'choice_rng': choice_rng, 'values': values, 'counts': counts, 'last_end': last_end, 'v_max': v_max, 'unvisited': unvisited, 'plan': plan, 'target': target, 'total': total, 'n_dec': n_dec, 'visit_pending': visit_pending, 'channels': channels, 'records': records, 'traces': traces, 'sleep_visits': sleep_visits, 'points': points, 'clock': clock, 'prev_cp': prev_cp, 'controller': controller, 'eyelid_checks': eyelid_checks, 'input_bits': input_bits, 'random_mask': random_mask, 'random_starts': random_starts, 'input_rooms': input_rooms, 'choices': choices, 'sleep_left': sleep_left, 't': t, 'snap': snap, 'checked': checked, 'sleep_learned': sleep_learned, 'mixer_history': mixer_history, 'mixer_sum': mixer_sum, 'mixer_n': mixer_n, 'previous_wall': previous_wall}
        saved = dict(source_hashes=source_hashes(), config=(seed, cortex, L, night_enabled, depth),
                     state=state, torch_rng=torch.get_rng_state())
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            pickle.dump(saved, f, protocol=5)
        temp.replace(path)
    if t < L:
        return dict(seed=seed, cortex=cortex, decision=t, complete=False,
                    segment_wall_s=segment_wall, wall_s=previous_wall)
    if n_dec:
        finish_room()
    if visit_pending is not None:
        life.snapshot(visit_pending)
    scores = [r['open'] for r in records]
    slept = sum(c == 'sleep' for c in channels)
    night_slept = sum(c == 'sleep' and night(i) for i, c in enumerate(channels))
    assert world.birth_log == w6_world.expected_birth_log(seed, PERIOD, L)
    assert not life.exam.ids & life.replay.ids and life.exam_drawn == 0
    assert len(channels) == L and len(records) == 8
    row = dict(seed=seed, arm=arm, L=L, period=128, night_enabled=night_enabled,
               T_open=float(np.mean(scores)), final=scores[-1], checkpoints=records,
               sleep_share=slept / L, sleep_decisions=slept, night_sleep_decisions=night_slept,
               night_sleep_share=night_slept / slept if slept else None,
               sleep_visits=sleep_visits, random_starts=[],
               birth_log=world.birth_log, sleep_checks=life.sleep_checks,
               finite=all(math.isfinite(v) for cp in records for v in [cp['open']] + [r['bits'] for r in cp['rooms']]),
               wall_s=previous_wall, segment_wall_s=segment_wall, cortex=cortex)
    if arm == 'fixed_random':
        assert np.array_equal(random_mask, np.array(channels) == 'sleep')
    if arm == 'fixed_night':
        assert all((c == 'sleep') == night(i) for i,c in enumerate(channels))
    row['input_retina'] = input_bits if arm == 'pressure_retina' else []
    row['input_rooms'] = input_rooms
    row['choices'] = choices
    row['preq_bits'], row['preq_symbols'] = life.preq_bits, life.preq_symbols
    row['learner_checksum'] = eyelid_checksum(life, SimpleNamespace(), ())
    day_sleeps = [r for r in input_rooms if r['asleep'] and not night(r['t'])]
    row['day_sleep_decisions'] = len(day_sleeps)
    row['day_noise_sleep_decisions'] = sum(r['kind'] == 'N' for r in day_sleeps)
    row['day_noise_sleep_share'] = row['day_noise_sleep_decisions'] / len(day_sleeps) if day_sleeps else None
    row['random_starts'] = random_starts if arm == 'fixed_random' else []
    row['eyelid_checks'] = eyelid_checks
    if trace:
        row['trace'] = traces
    if not row['finite'] or not math.isfinite(row['T_open']):
        raise RuntimeError('nonfinite score')
    row['glance_log'] = life.glance_log
    row['preq_bps'] = life.preq_bits / life.preq_symbols if life.preq_symbols else None
    row['mixer_history'] = mixer_history
    row['initial_mixer_weights'] = ([1.] if cortex == 'bank_1' else
        [1.] * (depth or 4) if cortex == 'deep_4_open' else [1.] + [0.] * ((depth or 4)-1))
    row['final_mixer_weights'] = weights(life.cortex)
    row['visits'] = life.visit_rows
    row['forgetting_exam_wall_s'] = life.exam_wall_s
    row['adapter_resets'] = life.reset_log
    row['complete'] = True
    return row



def run_life(seed,cortex='deep_norm',logging=True,frozen=False,audit=False,**kwargs):
    assert cortex in CORTICES
    with patch.object(w,'GeoMixer',norm.NormalizedMixer), \
         patch.object(m7,'score_sequences',w.score_sequences), \
         patch.object(TrackedLife,'logging',logging), \
         patch.object(TrackedLife,'keyed',cortex=='deep_norm_keyed'), \
         patch.object(TrackedLife,'frozen',frozen),patch.object(TrackedLife,'audit',audit):
        return _run_life(seed,cortex,**kwargs)


def load_checkpoint(path):
    with Path(path).open('rb') as f:
        return pickle.load(f)


def exact_state(a,b):
    """Compare persisted experiment values, excluding wall timings and log-only data."""
    ignore = {'learn_s','score_s','exam_wall_s','visit_rows','pending_exams','active_visit',
              'forgetting_enabled','reset_log','adapter_audit','audit','frozen'}
    seen=set()
    keepalive=[]
    def compare(x,y,path='state'):
        pair=(id(x),id(y))
        if pair in seen:return
        seen.add(pair)
        keepalive.extend((x,y))
        if path.rsplit('.',1)[-1] in ignore or path.endswith('previous_wall') or path.endswith('clock'):
            return
        if isinstance(x,torch.Tensor):
            assert torch.equal(x,y),path
        elif isinstance(x,np.ndarray):
            assert np.array_equal(x,y),path
        elif isinstance(x,np.random.Generator):
            assert x.bit_generator.state == y.bit_generator.state,path
        elif isinstance(x,torch.optim.Optimizer):
            compare(x.state_dict(),y.state_dict(),path)
        elif isinstance(x,nn.Module):
            compare(x.state_dict(),y.state_dict(),path)
            if hasattr(x,'opt'):compare(x.opt,y.opt,path+'.opt')
        elif isinstance(x,dict):
            assert x.keys()==y.keys(),path
            for k in x: compare(x[k],y[k],path+'.'+str(k))
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y),path
            for i,(u,v) in enumerate(zip(x,y)): compare(u,v,path+'.'+str(i))
        elif hasattr(x,'__dict__'):
            compare({k:v for k,v in vars(x).items() if k not in ignore},
                    {k:v for k,v in vars(y).items() if k not in ignore},path)
        elif hasattr(x,'__slots__'):
            for k in x.__slots__: compare(getattr(x,k),getattr(y,k),path+'.'+k)
        else:
            assert x==y,path
    compare(a,b)


def smoke_job(out,label,arm,kwargs):
    os.environ['W12_SMOKE_PROGRESS']='1'
    m10._threads()
    out=Path(out)
    path=out/f'smoke-{label}.pkl'
    receipt=out/f'smoke-{label}-receipt.json'
    hashes=norm.source_hashes() if arm is None else source_hashes()
    if path.exists() and receipt.exists():
        cached=json.loads(receipt.read_text())
        if cached['hashes']==hashes and cached['kwargs']==kwargs and cached['checkpoint_sha256']==hashlib.sha256(path.read_bytes()).hexdigest():
            print(f'SMOKE cached {label}',flush=True)
            return
    start=time.perf_counter()
    if arm is None:
        row=norm.run_life(156,checkpoint=path,**kwargs)
    else:
        row=run_life(156,arm,checkpoint=path,**kwargs)
    dump(receipt,dict(hashes=hashes,kwargs=kwargs,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      row=row,wall_s=time.perf_counter()-start))
    print(f'SMOKE complete {label} wall_s={time.perf_counter()-start:.3f}',flush=True)


def smoke_followup(out,arm,prefix,initial):
    out=Path(out)
    m10._threads()
    os.environ['W12_SMOKE_PROGRESS']='1'
    checks=[]
    def record(name,**kw):
        checks.append(dict(check=name,**kw))
        print(json.dumps(checks[-1]),flush=True)
    def run(label,arm,**kw):
        path=out/f'smoke-{label}.pkl'
        row=run_life(156,arm,checkpoint=path,**kw)
        return row,load_checkpoint(path)
    off,soff=run(prefix+'-off',arm,resume=initial,stop_at=640)
    # Change only logging in a copy of the exact same learner checkpoint.
    saved=load_checkpoint(initial);saved['state']['life'].forgetting_enabled=True
    on_path=out/f'smoke-{prefix}-logging-start.pkl'
    with on_path.open('wb') as f:pickle.dump(saved,f,protocol=5)
    on,son=run(prefix+'-on',arm,resume=on_path,stop_at=640)
    exact_state(soff['state'],son['state'])
    visits=son['state']['life'].visit_rows
    paired=[r for r in visits if r['forgetting_bps'] is not None]
    assert visits and paired and all(math.isfinite(r['forgetting_bps']) for r in paired)
    record('forgetting_no_life_effect',cortex=arm,through=640,visits=len(visits),paired=len(paired),exact=True)
    # Non-checkpoint split inside a visit/sleep; adapters and Adam states included.
    mid,smid=run(prefix+'-mid',arm,resume=on_path,stop_at=571)
    resumed,sres=run(prefix+'-resumed',arm,resume=out/f'smoke-{prefix}-mid.pkl',stop_at=640)
    exact_state(son['state'],sres['state'])
    assert son['state']['life'].visit_rows==sres['state']['life'].visit_rows
    assert son['state']['life'].pending_exams.keys()==sres['state']['life'].pending_exams.keys()
    record('exact_resume',cortex=arm,split=571,end=640,parameters_optimizer_rng_traces=True)
    return checks


def smoke(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    payload=dict(ok=False,source_hashes=source_hashes(),checks=[],workers=1,L=4096)
    tick=time.perf_counter()
    def record(name,**kw):
        row=dict(check=name,**kw);payload['checks'].append(row)
        print(json.dumps(row),flush=True);dump(out/'smoke.json',payload)
    def run(label,arm,**kw):
        path=out/f'smoke-{label}.pkl'
        row=run_life(156,arm,checkpoint=path,**kw)
        return row,load_checkpoint(path)
    try:
        m10._threads()
        # Same first 512 decisions of the actual 4096-decision life, not L=512.
        ref_path=out/'smoke-w11b.pkl'
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        tasks=[('w11b',None,dict(stop_at=512)),
               ('baseline512','deep_norm',dict(stop_at=512,logging=False)),
               ('frozen512','deep_norm_keyed',dict(stop_at=512,logging=False,frozen=True,audit=True)),
               ('keyed512','deep_norm_keyed',dict(stop_at=512,logging=False,audit=True))]
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
            futures=[pool.submit(smoke_job,str(out),label,arm,kw) for label,arm,kw in tasks]
            for f in futures:f.result()
        sa=load_checkpoint(out/'smoke-baseline512.pkl')
        sb=load_checkpoint(out/'smoke-frozen512.pkl')
        orig=load_checkpoint(ref_path)['state']; aa=sa['state'];bb=sb['state']
        for key in ('choices','channels','input_rooms','input_bits','records','sleep_visits'):
            assert orig[key]==aa[key]==bb[key],key
        for key in ('glance_log','preq_bits','preq_symbols'):
            assert getattr(orig['life'],key)==getattr(aa['life'],key)==getattr(bb['life'],key),key
        for left,right in ((orig['life'].cortex,aa['life'].cortex),(aa['life'].cortex,bb['life'].cortex)):
            assert all(torch.equal(x,y) for x,y in zip(BASE_DEEP.clone_params(left),BASE_DEEP.clone_params(right)))
            assert left.live_matches(right.clone_live())
        assert all(not r['changed'] for r in bb['life'].cortex.adapter_audit)
        record('W11b_and_frozen_keyed_exact',seed=156,decisions=512,glances=len(bb['life'].glance_log),max_bits_abs=0)
        # Resume all paths past age 512 so visit exams and natural births run.
        sc=load_checkpoint(out/'smoke-keyed512.pkl')
        audits=sc['state']['life'].cortex.adapter_audit
        assert len(audits)>=512 and any(not r['wake'] for r in audits)
        assert all(r['changed']==[r['slot']] for r in audits)
        record('slot_checksums_512',decisions=512,glances=len(audits),wake=sum(r['wake'] for r in audits),
               replay=sum(not r['wake'] for r in audits),unrelated_changes=0)
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
            jobs=[pool.submit(smoke_followup,str(out),arm,prefix,out/f'smoke-{prefix}512.pkl')
                  for arm,prefix in [('deep_norm','baseline'),('deep_norm_keyed','keyed')]]
            for f in jobs:
                for check in f.result():
                    record(check.pop('check'),**check)
        keyed=sc['state']['life'].cortex
        for c in range(w4.N_CH):
            keyed.reset_slot(c)
            for layer in keyed.adapters:
                a=layer[c]
                assert torch.count_nonzero(a.A)==0 and torch.equal(a.B,a.initial_B) and not a.opt.state
                assert torch.count_nonzero(a(torch.ones(2,m7.UNITS,dtype=torch.complex64)))==0
        assert sc['state']['life'].reset_log and all(r['zero'] for r in sc['state']['life'].reset_log)
        record('birth_reset',natural_births=len(sc['state']['life'].reset_log),all_slots_checked=19,zero_effective_readout=True)
        estimates,parts,bounds,timings={},{},{},{}
        for arm in CORTICES:
            with patch.object(w,'GeoMixer',norm.NormalizedMixer):
                obj=BASE_DEEP() if arm=='deep_norm' else KeyedCortex()
            tok=np.arange(64)%len(m7.ALPHA)
            start=time.perf_counter();obj.learn_glance(tok,0,-1);learn=time.perf_counter()-start
            def rate(batch,length):
                x=torch.arange(batch*length).reshape(batch,length)%len(m7.ALPHA)
                start=time.perf_counter()
                obj.score_sequences(x,torch.full((batch,),-1),torch.arange(batch)%19)
                return time.perf_counter()-start
            one,room,store,exams,visit=rate(1,64),rate(m7.R,64),rate(18*m7.R,64),rate(18,2048),rate(1,FORGETTING_SYMBOLS)
            # A plan supplies eight stay decisions; each sleep chunk consumes
            # eight decisions. Thus plan/sleep closures contribute at most one
            # visit per four decisions, plus boundary/birth closures. Each visit
            # permits one end exam and one before-next exam. Charge the full
            # store at every birth as well, even though only keyed needs it.
            per=learn+max(3*room+one,store)+store/128
            for count in range(1,65):
                size=math.ceil(4096/count)
                cp=min(8,math.ceil(size/512)+1)
                visit_exams=4*math.ceil(size/8)+2*math.ceil(size/128)+10
                bound=30+PART_MARGIN*(size*per+visit_exams*visit+cp*exams)
                if bound<=3600:
                    parts[arm]=count;bounds[arm]=bound;break
            else:raise RuntimeError('cannot bound part below 60 minutes')
            estimates[arm]=30+PART_MARGIN*(4096*per+(4*math.ceil(4096/8)+2*32+10)*visit+8*exams)
            timings[arm]=dict(learn_s=learn,one_s=one,room_s=room,full_store_s=store,
                               checkpoint_s=exams,visit_exam_s=visit,per_decision_s=per,
                               part_extra_exam_bound=visit_exams)
        payload['estimate']=dict(parts=parts,segment_wall_s=bounds,kernel_wall_s=estimates,
                                  timing=timings,limit_s=3600,margin=PART_MARGIN,startup_s=30)
        record('part_wall_bound',**payload['estimate'])
        payload['ok']=True
    except BaseException as exc:
        payload['error']=repr(exc);raise
    finally:
        payload['wall_s']=time.perf_counter()-tick;dump(out/'smoke.json',payload)
    return payload


def kernel_main(seed, cortex, part, parts, kernel_id, out='/kaggle/working'):
    assert seed in SEEDS and cortex in CORTICES and 1 <= part <= parts <= 64
    slug = f'w12-{cortex.replace("_", "-")}-s{seed}'
    assert kernel_id == 'ezzzzzx/' + slug + f'-p{part}'
    out = Path(out)
    name = f'{cortex}-s{seed}'
    resume = None
    if part > 1:
        hits = list(Path('/kaggle/input').rglob(f'{name}-p{part-1}.pkl'))
        assert len(hits) == 1, 'expected unique exact checkpoint from previous kernel part'
        resume = hits[0]
    end = L_SCORE if part == parts else L_SCORE * part // parts
    cp = out / f'{name}-p{part}.pkl' if part < parts else None
    start = time.perf_counter()
    row = run_life(seed, cortex, checkpoint=cp, resume=resume, stop_at=end)
    payload = dict(seed=seed, cortex=cortex, kernel_id=kernel_id, part=part, parts=parts,
                   workers=1, runs=[row], code_sha256=source_hashes(), wall_s=time.perf_counter()-start)
    if cp:
        payload['checkpoint_sha256'] = hashlib.sha256(cp.read_bytes()).hexdigest()
        payload['checkpoint_file'] = cp.name
    dump(out / f'{name}-p{part}.json', payload)
    print(json.dumps(dict(seed=seed, cortex=cortex, part=part, wall_s=payload['wall_s'],
                          T_open=row.get('T_open'), decision=end)), flush=True)


def stage(payload):
    assert payload['ok'] and payload['source_hashes'] == source_hashes()
    base = ROOT / 'kaggle/w12'
    code = base / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / name, code / name)
    dump(code / 'dataset-metadata.json', dict(title='pdp code w12', id=DATASET, licenses=[{'name':'other'}]))
    dump(base / 'code-sha256.json', source_hashes())
    old_manifest = json.loads((base/'manifest.json').read_text()) if (base/'manifest.json').exists() else []
    manifest = []
    for seed in SEEDS:
        for cortex in CORTICES:
            parts = payload['estimate']['parts'][cortex]
            previous = None
            for part in range(1, parts + 1):
                slug = f'w12-{cortex.replace("_", "-")}-s{seed}' + f'-p{part}'
                kid = 'ezzzzzx/' + slug
                folder = base / slug.removeprefix('w12-')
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
    hits = list(Path('/kaggle/input').rglob('w12_room_keyed.py'))
    assert len(hits) == 1, 'expected one W12 code dataset'
    code = str(hits[0].parent)
    sys.path.insert(0, code)
    os.environ['PYTHONPATH'] = code
    import w12_room_keyed as w11
    w11.kernel_main({seed}, {cortex!r}, {part}, {parts}, {kid!r})
'''
                (folder / 'kernel.py').write_text(src)
                manifest.append(dict(seed=seed, cortex=cortex, part=part, parts=parts,
                    folder=folder.name, kernel_id=kid, arms=['pressure_retina'],
                    depends_on=previous, output=f'{cortex}-s{seed}-p{part}.json'))
                previous = kid
    keep = {job['folder'] for job in manifest}
    for job in old_manifest:
        if job['folder'] not in keep:
            folder = base / job['folder']
            assert folder.parent == base and folder.name.startswith(('deep-norm-s','deep-norm-keyed-s'))
            if folder.exists(): shutil.rmtree(folder)
    dump(base / 'manifest.json', manifest)
    print(f'STAGED {len(manifest)} private CPU kernels', flush=True)



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--stage',action='store_true')
    args=parser.parse_args()
    out=ROOT/'results/w12'
    payload=smoke(out) if args.smoke else json.loads((out/'smoke.json').read_text())
    if args.stage:stage(payload)


if __name__=='__main__':
    # Persist classes under their importable name, matching the Kaggle entrypoint.
    import w12_room_keyed
    w12_room_keyed.main()
