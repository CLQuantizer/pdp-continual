"""Verify W12 speed-only change, measure conservative bounds, restage offline."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CURIO_LR']='0.004'
os.environ['PYTHONHASHSEED']='0'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import ast, json, hashlib, pickle
import torch
from unittest.mock import patch
import w12_room_keyed as w
from check_resume import compare
from smoke_finish import timing
import dispatch
from summarize import summarize
OUT=ROOT/'results/w12'


def exact():
    checks=[]
    for end in (128,):
        left=w.load_checkpoint(f'/tmp/w12-speed-original-{end}.pkl')
        right=w.load_checkpoint(f'/tmp/w12-speed-fixed-{end}.pkl')
        assert right['source_hashes']==w.source_hashes()
        compare(left['state'],right['state'])
        assert torch.equal(left['torch_rng'],right['torch_rng'])
        life=right['state']['life']
        checks.append(dict(check='unfixed_fixed_exact',seed=156,decisions=end,
            choices=len(right['state']['choices']),glances=len(life.glance_log),
            replay=sum(not g['wake'] for g in life.glance_log),max_bits_abs=0,
            parameters_gradients_optimizers_rng_and_store_exact=True))
    # Archived 512-decision evidence is bound to its exact original source.
    prior=json.loads((OUT/'pre-amendment-smoke.json').read_text())
    old=(OUT/'pre-amendment-source.py').read_bytes()
    assert hashlib.sha256(old).hexdigest()==prior['source_hashes']['w12_room_keyed.py']
    receipt=json.loads((OUT/'smoke-keyed512-receipt.json').read_text())
    path=OUT/'smoke-keyed512.pkl'
    assert receipt['checkpoint_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    def defs(source):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body
                if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a,b=defs(old),defs((OUT/'pre-speed-source.py').read_bytes())
    for name in ('Adapter','KeyedCortex','_run_life','run_life'):
        assert a[name]==b[name],name
    archive=w.load_checkpoint(path)
    assert archive['source_hashes']==prior['source_hashes']
    assert archive['config']==(156,'deep_norm_keyed',4096,True,None)
    for end in (128,256):
        cp=w.load_checkpoint(f'/tmp/w12-speed-fixed-{end}.pkl')
        assert cp['source_hashes']==w.source_hashes()
        fixed=cp['state']
        reference=archive['state']
        assert fixed['life'].glance_log==reference['life'].glance_log[:end]
        for field in ('channels','input_bits','input_rooms'):
            assert fixed[field]==reference[field][:end],field
        for field in ('choices','sleep_visits'):
            assert fixed[field]==[r for r in reference[field] if r['t']<end],field
    checks.append(dict(check='unfixed_fixed_exact',seed=156,decisions=256,
        max_bits_abs=0,every_glance_bit_hash_and_choice_exact=True,
        reference='hash-bound unfixed smoke-keyed512.pkl; identical learning/controller AST',
        reference_sha256=receipt['checkpoint_sha256']))
    # A short new-source split checks all pending buffers, gradients and RNGs.
    initial='/tmp/w12-speed-fixed-256.pkl'
    direct='/tmp/w12-speed-resume-direct.pkl'
    mid='/tmp/w12-speed-resume-mid.pkl'
    resumed='/tmp/w12-speed-resume-split.pkl'
    w.run_life(156,'deep_norm_keyed',resume=initial,checkpoint=direct,stop_at=260)
    w.run_life(156,'deep_norm_keyed',resume=initial,checkpoint=mid,stop_at=258)
    w.run_life(156,'deep_norm_keyed',resume=mid,checkpoint=resumed,stop_at=260)
    a,b=w.load_checkpoint(direct),w.load_checkpoint(resumed)
    compare(a['state'],b['state'])
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    checks.append(dict(check='exact_resume',start=256,split=258,end=260,
        parameters_gradients_optimizers_pending_buffers_and_rng_exact=True))
    # Zero-frozen path: no adapter forward/backward and exact baseline stream.
    states=[]
    for arm in w.CORTICES:
        path=f'/tmp/w12-speed-zero-{arm}.pkl'
        w.run_life(156,arm,frozen=True,checkpoint=path,stop_at=8)
        states.append(w.load_checkpoint(path))
    a,b=[s['state'] for s in states]
    for field in ('choices','channels','input_bits','input_rooms'):
        assert a[field]==b[field],field
    ca,cb=[s['life'].cortex for s in (a,b)]
    assert all(torch.equal(x,y) for x,y in zip(w.BASE_DEEP.clone_params(ca),w.BASE_DEEP.clone_params(cb)))
    assert ca.live_matches(cb.clone_live())
    assert a['life'].glance_log==b['life'].glance_log
    assert all(p.grad is None for layer in cb.adapters for adapter in layer for p in adapter.parameters())
    checks.append(dict(check='frozen_zero_exact',decisions=8,no_adapter_backward=True))
    # Locality includes explicit replay in a different physical room and reset.
    cp=w.load_checkpoint('/tmp/w12-speed-fixed-256.pkl');c=cp['state']['life'].cortex
    c.audit=True
    c.learn_glance(torch.arange(64)%41,3,-1,state=c.zero_state(),commit=False)
    assert c.adapter_audit[-1]['changed']==[c.channel_to_slot[3]]
    for slot in range(19):
        before=c.adapter_checksums();c.reset_slot(slot);after=c.adapter_checksums()
        assert {i for i,(x,y) in enumerate(zip(before,after)) if x!=y}<={slot}
        for layer in c.adapters:
            a=layer[slot]
            assert not torch.count_nonzero(a.A) and torch.equal(a.B,a.initial_B) and not a.opt.state
    checks.append(dict(check='replay_locality_and_reset',replay_channel=3,all_reset_slots=19,unrelated_changes=0))
    return checks


def main(checks=None):
    w.m10._threads()
    if checks is None:checks=exact()
    print(json.dumps(checks),flush=True)
    baseline=json.loads((OUT/'speed-baseline-wall.json').read_text())
    keyed=json.loads((OUT/'speed-fixed-wall.json').read_text())
    assert baseline['arm']=='deep_norm' and keyed['arm']=='deep_norm_keyed'
    for row in (baseline,keyed):
        assert row['decisions']==128 and row['source_hashes']==w.source_hashes()
    ratio=keyed['per_decision_s']/baseline['per_decision_s']
    cpu_ratio=keyed['cpu_s']/baseline['cpu_s']
    assert ratio<=1.3,ratio
    checks.append(dict(check='cost_per_decision',seed=156,decisions=128,
        baseline_s=baseline['per_decision_s'],keyed_s=keyed['per_decision_s'],ratio=ratio,
        cpu_ratio=cpu_ratio,target=1.3,host_load_varied=True))
    estimate=timing()
    old=json.loads((OUT/'smoke.json').read_text())
    payload=dict(ok=True,source_hashes=w.source_hashes(),checks=checks,workers=1,L=4096,
        estimate=estimate,prior_smoke='pre-speed-smoke.json',
        original_source_sha256=hashlib.sha256((OUT/'pre-speed-source.py').read_bytes()).hexdigest())
    if not (OUT/'pre-speed-smoke.json').exists():w.dump(OUT/'pre-speed-smoke.json',old)
    w.dump(OUT/'smoke.json',payload)
    w.stage(payload)
    jobs=json.loads((dispatch.BASE/'manifest.json').read_text())
    dispatch.check_layout(jobs,w.source_hashes())
    assert len(list(dispatch.BASE.glob('deep-norm*-s*-p*')))==len(jobs)
    for job in jobs:compile((dispatch.BASE/job['folder']/'kernel.py').read_text(),job['folder'],'exec')
    result=summarize(OUT,pending=True)
    assert result['expected_lives']==16 and result['scored_lives']==0
    previous=OUT/'SMOKE.md'
    if not (OUT/'pre-speed-SMOKE.md').exists():
        (OUT/'pre-speed-SMOKE.md').write_text(previous.read_text())
    base_profile=json.loads((OUT/'speed-baseline-profile.json').read_text())
    profile_path=OUT/'speed-original-128.json'
    if not profile_path.exists():profile_path=OUT/'speed-original-profile.json'
    old_profile=json.loads(profile_path.read_text())
    def entry(name,file=None):
        return next(r for r in old_profile['profile'] if r['name']==name and (file is None or r['file']==file))
    unique=entry('_unique_impl');routing=entry('logits','w12_room_keyed.py')
    adapter=entry('forward','w12_room_keyed.py');rescore=entry('_rescore')
    lines=[
        'W12 speed audit, seed 156; no scored lives launched.\n',
        'Cause: scoring repeated room discovery, masks and Python/module dispatch on every symbol and layer. '
        'The conservative part bound amplified the mixed-room store and exam costs. '
        'Routing now happens once per batch; single-room probes use their slot directly; '
        'mixed-room work runs in TorchScript with unchanged per-room GEMM shapes. '
        'Frozen-zero adapters are skipped; optimizers persist.\n',
        '| 128-decision profile (two local workers) | Baseline seconds | Unfixed keyed seconds |',
        '|---|---:|---:|']
    for field,label in [('wall_s','Wall'),('learn_s','Learning'),('score_s','Scoring'),('exam_s','Forgetting exams')]:
        lines.append(f"| {label} | {base_profile[field]:.3f} | {old_profile[field]:.3f} |")
    lines += ['\nBoth prefixes have 128 glances, zero replay and zero forgetting/T_open exams. '
        f"The keyed profile made {unique['calls']:,} unique calls ({unique['total_s']:.3f} s), "
        f"spent {routing['self_s']:.3f} s in the routing closure itself and {adapter['total_s']:.3f} s "
        'in adapter forward calls (nested cumulative times are not additive). '
        f"The birth-triggered store rescore took {rescore['total_s']:.3f} s. "
        'Late/full-store, replay and exam costs are covered by the separate operation measurements.\n',
        '| Serial unprofiled first 128 decisions | Seconds/decision | CPU seconds |',
        '|---|---:|---:|',
        f"| deep_norm | {baseline['per_decision_s']:.6f} | {baseline['cpu_s']:.3f} |",
        f"| deep_norm_keyed | {keyed['per_decision_s']:.6f} | {keyed['cpu_s']:.3f} |",
        f'\nKeyed/baseline wall cost: {ratio:.6f}; CPU cost: {cpu_ratio:.6f}; target ≤1.3. '
        'Host load varied between the serial runs; these measurements do not establish an inherent speedup.\n',
        'First 256 decisions: every glance bit hash, bit sum, room choice, input and sleep decision equals '
        'the hash-bound unfixed reference. Fresh first-128 state comparison includes all learner/adapter '
        'parameters, optimizer state, stores and RNGs. The archived learning/controller AST matches the '
        'unfixed source. Fresh frozen-zero, replay locality, all-slot reset and split-resume checks passed. '
        'Checkpoint paths for this audit are under /tmp; originals are preserved.\n',
        '| Operation timing, seconds | Baseline | Fixed keyed | Ratio |',
        '|---|---:|---:|---:|']
    for field,label in [('learn_s','Learn 64 symbols'),('one_s','Score one glance'),
                        ('room_s','Score one room reservoir'),('full_store_s','Rescore full store'),
                        ('checkpoint_s','T_open (2048 symbols)'),('visit_exam_s','Forgetting probe (256 symbols)'),
                        ('per_decision_s','Conservative per-decision cost')]:
        a=estimate['timing']['deep_norm'][field]
        b=estimate['timing']['deep_norm_keyed'][field]
        lines.append(f'| {label} | {a:.6f} | {b:.6f} | {b/a:.6f} |')
    lines += ['\nReplay cost is one learn plus one full-store rescore. Original stage full-store timings '
        'were 4.890/20.213 seconds (baseline/keyed); T_open 29.538/142.752 seconds. '
        'The original room fixture unnecessarily mixed 19 channels, but full-store cost dominated '
        'the old per-decision maximum. That fixture is now single-room.\n',
        '| Arm | Parts/life | Max decisions/part | Bound minutes (1.5×) |',
        '|---|---:|---:|---:|']
    for arm in w.CORTICES:
        count=estimate['parts'][arm]
        lines.append(f"| {arm} | {count} | {(4096+count-1)//count} | {estimate['segment_wall_s'][arm]/60:.6f} |")
    lines += [f'\n{len(jobs)} private CPU parts total; 16 lives, seeds 156–163. '
        'Forgetting exams remain 256 symbols; T_open remains 2048 symbols. '
        'All bounds include 30 seconds startup. The room fixture uses a single channel; '
        'mixed-room store/exam bounds remain conservative.\n',
        'Launch from /root/pdp; dispatcher loads .env itself:\n',
        '```sh',
        'setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &',
        '```',
        '\nRaw profile, cost and source evidence: speed-*.json, smoke.json, pre-speed-source.py. '
        'No network, no commit.']
    previous.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(ratio=ratio,estimate=estimate,parts=len(jobs))),flush=True)

if __name__=='__main__':main()
