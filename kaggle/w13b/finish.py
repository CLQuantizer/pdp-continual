"""Finish offline W13b validation/reporting. Never dispatches to Kaggle."""
import json
import math
import subprocess
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/w13b'
BASE=ROOT/'kaggle/w13b'

def run():
    smoke=json.loads((OUT/'smoke.json').read_text());assert smoke['ok']
    receipt=OUT/'isolated-optimization.json'
    isolated=json.loads(receipt.read_text()) if receipt.exists() else None
    if not isolated or not isolated.get('ok') or isolated['source_hashes']!=smoke['source_hashes']:
        import isolated_sleep
        isolated=isolated_sleep.run()
    assert isolated['ok']
    for script,args in [('dispatch.py',['--check-only']),('dispatch.py',['--offline-test']),('summarize.py',['--pending'])]:
        subprocess.run([sys.executable,str(BASE/script),*args],cwd=ROOT,check=True)
    data=json.loads((OUT/'results.json').read_text())
    assert data['scored_lives']==0 and data['seeds']==smoke['estimate']['seeds']
    assert data['bars']['forgetting']['required_count']==smoke['estimate']['required_count']
    assert data['bars']['T_open']['required_count']==smoke['estimate']['required_count']
    assert (OUT/'results.json').stat().st_size<100000
    assert 'glance_log' not in data and all('glance_log' not in row for row in data['runs'])
    manifest=json.loads((BASE/'manifest.json').read_text());estimate=smoke['estimate']
    assert len(manifest)==estimate['total_parts']<=300
    lines=['Seed 172. All checks below passed. Scored lives: 0/'+str(2*len(estimate['seeds']))+'.', '',
        '[Five-line profile diagnosis](PROFILE.md). Raw profiles, original W13b source, old reports and the inherited-source/AST audit are retained in profile-first/.', '',
        'The first 128 and 256 natural decisions contained no sleep. The independently computed base and stale4 256-decision states match exactly after unused treatment fields are normalized. The two dose-one W13 comparison paths fork this verified common wake-only prefix, then run independently to decision 512; prefix-reuse-*.json records provenance. No scored life uses prefix conversion.', '',
        '| Check | Measurement |','|---|---|']
    for c in smoke['checks']:
        lines.append('| '+c['check']+' | `'+json.dumps(c,sort_keys=True)+'` |')
    lines+=['', '| Isolated checkpoint-copy transition | Dose | Original rescores | Optimized rescores | Exact IDs, symbols, bits, state and RNG |', '|---|---:|---:|---:|---|']
    for c in isolated['checks']:
        label=c['arm']+(' versus W13 replay_stale' if c['W13_reference'] else ' versus original W13b')
        lines.append(f"| {label} | {c['dose']} | {c['original_rescores']} | {c['optimized_rescores']} | {c['exact']} |")
    lines+=['', 'The isolated transitions use copies of the decision-256 checkpoint and never enter a life. They exercise nonempty replay with actual selected glance IDs and ordered symbol/bit hashes, covering the changed path even though the natural 256-decision prefix had no sleep. Only timing counters are excluded from state comparisons; gradients, optimizer state, live traces, stores, controller state and RNGs are compared exactly.', '',
        '| Arm | Parts/life | Max decisions/part | Bound minutes, 1.5× |', '|---|---:|---:|---:|']
    for arm,parts in estimate['parts'].items():
        lines.append(f"| {arm} | {parts} | {math.ceil(4096/parts)} | {estimate['segment_wall_s'][arm]/60:.6f} |")
    lines+=['',f"Eight seeds require {estimate['eight_seed_total_parts']} parts, above 300. The amendment selects seeds {estimate['seeds'][0]}–{estimate['seeds'][-1]}: **{len(manifest)} private CPU parts**, with bars 1 and 2 requiring ≥ {estimate['required_count']} of {len(estimate['seeds'])}. Precondition ≥0.10 and mean prequential delta ≤+0.02 are unchanged. Selection preceded all scored runs.", '',
        'Bounds use measured single-thread operations, full exam-store capacity, 30 seconds startup, checkpoint exams, 256-symbol forgetting probes and birth-rescore allowance. Each sleep keeps all sequential learning steps and one final inherited full-store rescore. These are planning bounds, not measured full-life costs.', '',
        f"Dispatcher layout/hash/privacy checks and all six offline regression tests passed (account cap, resume/recovery, float tolerance, corrupt metrics, dose-four accounting, registered bars, cost sums and small reports). Pending results.json is {(OUT/'results.json').stat().st_size} bytes, with no per-glance arrays. All scheduler calls in the regression tests were mocked; no kernels were launched.", '',
        'Measured cost per life remains NA until scored parts finish; assembly sums each life’s part wall_s receipts. Every original artifact and all checkpoints are retained. W13 and all inherited sources match their original hashes. No existing artifacts were deleted. No network calls, scored runs or commits were performed. Local profiling and verification exceeded the rough 90-minute budget.', '',
        'Orchestrator launch from the repository root; dispatcher loads .env itself:', '', '```sh',
        'setsid .venv/bin/python -u kaggle/w13b/dispatch.py >> results/w13b/dispatch.log 2>&1 < /dev/null &', '```', '']
    (OUT/'SMOKE.md').write_text('\n'.join(lines))
    receipt=dict(ok=True,total_parts=len(manifest),seeds=estimate['seeds'],required_count=estimate['required_count'],
        offline_tests=6,results_json_bytes=(OUT/'results.json').stat().st_size,source_hashes=smoke['source_hashes'])
    (OUT/'final-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('OFFLINE FINISH '+json.dumps({k:v for k,v in receipt.items() if k!='source_hashes'}),flush=True)

if __name__=='__main__':run()
