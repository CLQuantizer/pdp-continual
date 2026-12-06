"""Offline final staging audit and numeric handoff; never launches kernels."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import w13_stale_replay as w
import dispatch as d


def main():
    out=ROOT/'results/w13'
    smoke=json.loads((out/'smoke.json').read_text())
    assert smoke['ok'] and smoke['source_hashes']==w.source_hashes()
    selection=json.loads((out/'selection-smoke.json').read_text());assert selection['ok']
    manifest=json.loads((d.BASE/'manifest.json').read_text())
    d.check_layout(manifest,w.source_hashes())
    for job in manifest:compile((d.BASE/job['folder']/'kernel.py').read_text(),job['folder'],'exec')
    # Confirm target per-glance odds in every room pair in the actual first sleeps.
    for arm,audits in smoke['first_three_sleeps'].items():
        assert len(audits)==3
        for audit in audits:
            rooms=audit['rooms']
            for a in rooms:
                for b in rooms:
                    assert math.isclose((a['weighted_share']/a['stored'])/(b['weighted_share']/b['stored']),
                        (1+a['staleness'])/(1+b['staleness']),rel_tol=1e-12)
    result=d.summary.summarize(out,pending=True)
    assert result['scored_lives']==0 and result['expected_lives']==16
    assert len((out/'results.json').read_bytes())<100000
    lines=['Seed 164; L=4096; first 512 decisions measured. Scored lives: 0/16.','',
        '| Check | Measurement |','|---|---|']
    for check in smoke['checks']:lines.append('| '+check['check']+' | '+json.dumps(check,sort_keys=True)+' |')
    lines+=['','| Prefix | Seed | Decisions | Wall seconds |','|---|---:|---:|---:|']
    for label in ('base','zero','stale','reference'):
        receipt=json.loads((out/f'smoke-{label}.json').read_text())
        assert receipt['source_hashes']==w.source_hashes()
        lines.append(f"| {label} | 164 | 512 | {receipt['wall_s']:.6f} |")
    lines+=['',f"Controlled selection: {selection['synthetic_draws']} draws; stale expected share {selection['stale_expected_share']:.6f}; realized {selection['stale_realized_share']:.6f}; uniform {selection['stale_uniform_share']:.6f}.",'',
        'Audit-only treatment flags and room-share reports are excluded from all-zero learner equivalence. Weights, gradients, optimizer state, RNGs, live traces, store contents, actions, losses and probe buffers are compared exactly. The baseline is also compared directly to W12 deep_norm on seed 164.','',
        '| Arm | Parts/life | Max decisions/part | Bound minutes, 1.5× |',
        '|---|---:|---:|---:|']
    estimate=smoke['estimate']
    for arm in w.CORTICES:
        parts=estimate['parts'][arm]
        lines.append(f"| {arm} | {parts} | {math.ceil(4096/parts)} | {estimate['segment_wall_s'][arm]/60:.6f} |")
    lines+=['',f'{len(manifest)} private CPU parts total; seeds 164–171, both arms. Bounds include 30 seconds startup, full-store rescoring, 256-symbol forgetting probes and 2048-symbol T_open exams.','',
        '| Measured operation, seconds | replay_base | replay_stale |','|---|---:|---:|']
    for field in estimate['timing'][w.CORTICES[0]]:
        lines.append('| '+field+' | '+' | '.join(f"{estimate['timing'][a][field]:.6f}" for a in w.CORTICES)+' |')
    lines+=['','First three sleep decisions; one draw each. Uniform share is the base distribution; weighted share is the stale target, displayed for both arms. Realized share is the observed arm draw. Per-glance odds increase exactly with 1+s; room totals also depend on stored counts.','',
        '| Arm | Decision | Slot | Staleness | Stored | Uniform share | Weighted share | Realized share |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,audits in smoke['first_three_sleeps'].items():
        for audit in audits:
            for r in audit['rooms']:
                lines.append(f"| {arm} | {audit['t']} | {r['slot']} | {r['staleness']} | {r['stored']} | {r['uniform_share']:.6f} | {r['weighted_share']:.6f} | {r['realized_share']:.6f} |")
    chunks=json.loads((out/'sleep-chunks.json').read_text())
    assert chunks['ok'] and chunks['source_hashes']==w.source_hashes()
    lines+=['','First three eight-decision sleep chunks; independent reconstruction matches every replay channel, replay RNG, store replacement RNG, coin RNG and final reservoir IDs through decision 512.','',
        '| Arm | Sleep start | Slot | Staleness first..last | Stored | Uniform share | Weighted share | Replayed | Realized share |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for run in chunks['runs']:
        for b in run['sleeps']:
            for r in b['rooms']:
                lines.append(f"| {run['arm']} | {b['t']} | {r['slot']} | {r['staleness_first']}..{r['staleness_last']} | {r['stored']} | {r['uniform_share']:.6f} | {r['weighted_share']:.6f} | {r['selected']} | {r['realized_share']:.6f} |")
    adoption=json.loads((out/'smoke-adoption.json').read_text())
    assert adoption['ok'] and adoption['new_source_hashes']==w.source_hashes()
    lines+=['','Smoke-only correction: no eligible natural old-room visit had closed by decision 544. The 256-symbol end/before-next hooks and pending-probe serialization were exercised on isolated copies, with no learning or RNG effect. Actual resume states were compared separately; no synthetic visit enters a scored life.',
        'All seven original checkpoints and receipts are preserved under pre-probe-smoke/. Only smoke() changed in the complete module AST; every other source hash and every saved experiment state remained exact. Headers were rebound to the corrected smoke version. The machine, sampler, learning rule, loop and bars were unchanged. Proof: smoke-adoption.json.']
    lines+=['','Launch from /root/pdp (dispatcher loads .env itself):','',
        '```sh','setsid .venv/bin/python -u kaggle/w13/dispatch.py >> results/w13/dispatch.log 2>&1 < /dev/null &','```','',
        'After launch, the dispatcher assembles RESULTS.md and small results.json automatically. Reassembly:',
        '', '```sh','.venv/bin/python kaggle/w13/dispatch.py --assemble-only','```','',
        'No network calls, scored runs, deletions of existing artifacts or commits were performed by this worker. Offline scheduler calls are mocked.']
    (out/'SMOKE.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(parts=len(manifest),parts_per_life=estimate['parts'],bound_s=estimate['segment_wall_s'],
        results_bytes=(out/'results.json').stat().st_size,source_files=len(w.CODE_FILES))),flush=True)

if __name__=='__main__':main()
