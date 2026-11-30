"""Offline, single-worker W11b smoke; no scored life is completed locally."""
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CURIO_LR'] = '0.004'
os.environ['PYTHONHASHSEED'] = '0'
if os.environ.get('_W11B_SMOKE') != '1':
    os.environ['_W11B_SMOKE'] = '1'
    os.execv(sys.executable, [sys.executable] + sys.argv)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import importlib.util
import json
import pickle
import time
from unittest.mock import patch
import numpy as np
import torch
import w11b_norm as n
w = n.w
OUT = n.ROOT / 'results/w11b'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    payload = dict(ok=False, workers=1, L=4096, source_hashes=n.source_hashes(), checks=[])
    def record(name, **data):
        payload['checks'].append(dict(check=name, **data))
        n.dump(OUT/'smoke.json', payload)
        print(json.dumps(payload['checks'][-1]), flush=True)
    w.m10._threads()
    # Hold both mixers at Wait's selector throughout the first 256 decisions.
    # Own-loss learning, replay, choices and sleep are fully active.
    def frozen_step(*args, **kwargs):
        return None
    original_step = torch.optim.Adam.step
    def banks_only(opt, *args, **kwargs):
        if len(opt.param_groups[0]['params']) == 1:
            return None
        return original_step(opt, *args, **kwargs)
    fields = ('preq_bits','preq_symbols','choices','sleep_visits','input_retina',
              'input_rooms','glance_log','mixer_history','final_mixer_weights','checkpoints')
    # Partial checkpoints keep W11's true L4096 exam schedule.
    def capture_run(fn, path, **kwargs):
        if path.name.startswith('fixed-') and path.exists():
            with path.open('rb') as f:
                saved=pickle.load(f)
            expected=w.source_hashes() if path.name=='fixed-ref.pkl' else n.source_hashes()
            assert saved['source_hashes']==expected
            assert saved['state']['t']==kwargs['stop_at']==256
            print('REUSE '+path.name,flush=True)
            return {},saved
        row = fn(132, checkpoint=path, **kwargs)
        with path.open('rb') as f:
            saved = pickle.load(f)
        return row, saved
    with patch.object(torch.optim.Adam, 'step', banks_only), patch.object(n.NonnegativeAdam, 'step', frozen_step):
        print('START fixed-selector W11 prefix',flush=True)
        ref, a = capture_run(lambda seed, **kw: w.run_life(seed, 'deep_4', **kw), OUT/'fixed-ref.pkl', stop_at=256)
        print('START fixed-selector normalized prefix',flush=True)
        norm, b = capture_run(n.run_life, OUT/'fixed-norm.pkl', stop_at=256)
    for key in ('channels','records','choices','sleep_visits','input_bits','input_rooms','mixer_history'):
        assert a['state'][key] == b['state'][key], key
    assert a['state']['life'].glance_log == b['state']['life'].glance_log
    for x,y in zip(a['state']['life'].cortex.clone_params(), b['state']['life'].cortex.clone_params()):
        assert torch.equal(x,y)
    record('selector_exact', seed=132, decisions=256, bits_exact=True, choices_exact=True, sleeps_exact=True, params_exact=True)
    del a,b
    import gc
    gc.collect()
    # Run the first actual 512-decision part, including the unchanged W11 exam at 512.
    extrema = dict(min_weight=1., max_probability_sum_error=0., updates=0)
    original = w.DeepCortex.learn_glance
    def observe(self, *args, **kwargs):
        bits = original(self, *args, **kwargs)
        raw = self.mixer.raw.detach()
        assert torch.isfinite(raw).all() and (raw >= 0).all() and raw.sum() > 0
        error = float((self.last_logits.softmax(-1).sum(-1)-1).abs().max())
        assert error <= 1e-6
        extrema['min_weight'] = min(extrema['min_weight'], float(raw.min()))
        extrema['max_probability_sum_error'] = max(extrema['max_probability_sum_error'], error)
        extrema['updates'] += 1
        if extrema['updates'] % 128 == 0:
            print('PROGRESS '+json.dumps(extrema),flush=True)
        return bits
    print('START learned 512-decision part',flush=True)
    tick = time.perf_counter()
    with patch.object(w.DeepCortex, 'learn_glance', observe):
        part, full = capture_run(n.run_life, OUT/'part1.pkl', stop_at=512, check_eyelid=True)
    measured = time.perf_counter()-tick
    record('probability_and_projection', seed=132, decisions=512, **extrema)
    n.dump(OUT/'smoke-part1.json', part)
    assert full['state']['eyelid_checks'] and all(x['intact'] for x in full['state']['eyelid_checks'])
    life = full['state']['life']
    assert life.preq_symbols == sum(g['n'] for g in life.glance_log if g['preq'])
    assert np.isclose(life.preq_bits, sum(g['bits'] for g in life.glance_log if g['preq']), rtol=1e-14, atol=1e-9)
    record('eyelid_and_preq', checks=len(full['state']['eyelid_checks']), intact=True)
    # Split inside a pending visit, then compare every saved value except timing
    # and pickle-byte hashes (memoization changes across serialization).
    print('START split-resume comparison',flush=True)
    _, first = capture_run(n.run_life, OUT/'split.pkl', stop_at=253, check_eyelid=True)
    del first
    gc.collect()
    _, resumed = capture_run(n.run_life, OUT/'resumed.pkl', stop_at=512, resume=OUT/'split.pkl', check_eyelid=True)
    spec=importlib.util.spec_from_file_location('w11b_checkpoint_values', n.ROOT/'kaggle/w11b/check_checkpoint.py')
    checker=importlib.util.module_from_spec(spec); spec.loader.exec_module(checker)
    for saved in (full,resumed):
        saved['state'].pop('previous_wall')
        saved['state']['clock'].pop('eval')
        saved['state']['life'].learn_s=0.
        saved['state']['life'].score_s=0.
        for e in saved['state']['eyelid_checks']:
            e.pop('before'); e.pop('after')
    checker.equal_values(full,resumed)
    record('split_resume_exact', split=253, decisions=512, all_saved_values_exact=True)
    a,b = full['state']['life'].cortex,resumed['state']['life'].cortex
    tokens=np.arange(w.m7.CHUNK,dtype=np.int64)%len(w.m7.ALPHA)
    for commit in (True,False):
        x=a.learn_glance(tokens,0,a.prev_symbol,state=None if commit else a.zero_state(),commit=commit)
        y=b.learn_glance(tokens,0,b.prev_symbol,state=None if commit else b.zero_state(),commit=commit)
        assert np.array_equal(x,y)
        checker.equal_values(a,b)
    record('next_wake_and_replay_exact', max_bits_abs=0)
    # Zero fallback, projection and scale invariance, independent of the life.
    mix=n.NormalizedMixer('test',1,4,torch.zeros(1,4))
    assert torch.equal(mix.W,torch.tensor([[1.,0.,0.,0.]]))
    with torch.no_grad(): mix.raw.fill_(-1)
    mix.opt.step()
    assert torch.equal(mix.raw,torch.tensor([[1.,0.,0.,0.]]))
    record('all_zero_fallback', exact=True)
    # Scale the slowest measured W11 part rate to one new 512-decision part,
    # including a 50% margin for speed variation and normalization overhead.
    old=json.loads((n.ROOT/'results/w11/results.json').read_text())
    rates=[]
    for seed in n.SEEDS:
        rows=[k for k in old['kernels'] if k['seed']==seed and k['cortex']=='deep_4']
        assert len(rows)==12
        for row in rows:
            end=4096*row['part']//12
            begin=4096*(row['part']-1)//12
            rates.append(row['wall_s']/(end-begin))
    maximum=max(rates)*512
    assert maximum*1.5 < 3600
    payload['estimate']=dict(parts={'deep_4_norm':8}, kernel_wall_s={'deep_4_norm':8*maximum},
        segment_wall_s={'deep_4_norm':maximum*1.5},limit_s=3600,margin=1.5,
        measured_w11_worst_decision_rate_s=max(rates),measured_local_part_s=measured,local_part_decisions=512,local_validation_overhead=True,
        basis='slowest measured W11 part rate over seeds 132–137, scaled to 512 decisions; 50% margin')
    record('measured_part_wall', local_wall_s=measured, decisions=512, **payload['estimate'])
    assert payload['source_hashes']==n.source_hashes()
    payload.update(ok=True,wall_s=time.perf_counter()-start)
    n.dump(OUT/'smoke.json',payload)
    n.stage(payload)
    for path in OUT.glob('*.pkl'): path.unlink()


if __name__ == '__main__':
    main()
