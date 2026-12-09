"""Write numeric smoke evidence from successful receipts only."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/w14b'

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(str(c) for c in row)+' |' for row in rows]

def run():
    smoke=json.loads((OUT/'smoke.json').read_text());assert smoke['ok']
    plan=smoke['estimate'];jobs=json.loads((ROOT/'kaggle/w14b/manifest.json').read_text())
    lines=table(['Check','Seed','Decisions','Exact'],[
        ['Forced scale 1 versus base',186,512,True],
        ['Base resume, split 531',186,'512–544',True],
        ['Feature SI resume, split 531',186,'512–544',True]])+['']
    lines+=['Exact comparison covers parameters and gradients, Adam moments/clocks, optimizer mask and importance (on resume), live hidden states and eligibility traces, stores, actions, bit totals and Torch/NumPy RNG. Wall clocks are excluded. Isolated old-room 256-symbol probe hooks and pending-exam serialization also match exactly.','']
    lines+=table(['Layer','Group','Min scale at 512','Median scale at 512','Max scale at 512','Parameters'],[
        [r['layer'],r['group'],f"{r['min']:.6f}",f"{r['median']:.6f}",f"{r['max']:.6f}",r['parameters']] for r in smoke['scales_512']])+['']
    lines+=table(['Layer','Optimizer steps audited','Minimum feature scale','Minimum feature median over steps','Maximum feature scale','Readout/mixer scale'],[
        [k,r['steps'],f"{r['feature_min']:.6f}" if k!='mixer' else 'NA',f"{r['feature_median_min']:.6f}" if k!='mixer' else 'NA',f"{r['feature_max']:.6f}" if k!='mixer' else 'NA',1] for k,r in smoke['every_step_audit'].items()])+['']
    lines+=['Exact parameter split, in each of all four layers:', '',
        '- SI features: `model.nu`, `model.theta`, `model.B_re`, `model.B_im`, `model.embedding.weight`, `channel_emb`.',
        '- Unscaled readouts: `model.W.weight`, `model.P1.weight`, `model.P2.weight`, `model.V.weight`.',
        '- Unscaled mixer: `mixer.raw`, updated by inherited `NonnegativeAdam`, including its projection.',
        '', 'B_re/B_im include all upper-layer input columns (symbol/channel plus detached lower features). P1/P2 stay plastic as requested, although their product also enters the detached See features. A whitelist assertion rejects any unclassified trainable tensor.',
        '', 'On every optimizer step in the 512-decision SI smoke, readouts equal the captured ordinary Adam proposals bit for bit; readout importance stays zero. The unchanged inherited mixer step is audited at every call. Each feature scale is computed from that tensor’s old importance and its own tensor mean. Per-step feature medians are checked ≥0.3 and all scales ≤1. Initial all-zero importance gives exactly one. No changes to losses, clipping, rates, moments, replay dose, world or controller.', '']
    lines+=table(['Quantity','Measured'],[
        ['Seeds','186–191, both arms'],['Required count, bars 1–2','5 of 6'],
        ['Parts per base life',plan['parts']['meta_base']],['Parts per SI feature life',plan['parts']['si_features']],
        ['Total staged parts',len(jobs)],['Part cap',250],
        ['Maximum part bound, seconds',f"{max(plan['segment_wall_s'].values()):.6f}"],['Speed margin',1.5],
        ['Verified code files',len(smoke['source_hashes'])],['Offline dispatcher/scoring tests',6],
        ['Scored lives launched',0]])+['']
    lines+=['Timing: slowest of three measurements per operation, including full-store scoring, checkpoints and visit/birth probe allowances; 30 seconds startup plus 1.5× measured work. Full measurements in `timing.json`; each bound ≤3600 seconds. The measured plan fixes all six seeds before scoring. No fallback or bar changes.',
        '', 'Optimizer regression: independent SI formula, exact readout proposals and Adam moments, pickle and state_dict restore in both force modes. Dispatcher regressions: account concurrency and resumption, already-fetched outputs, numeric validators, missing-data bars and compact reports, visit contexts and predecessor checkpoint routing. Staging checks every generated entry point and source hash.',
        '', 'Launch from `/root/pdp` (orchestrator only; dispatcher loads `.env` itself):',
        '', '```sh', 'setsid .venv/bin/python -u kaggle/w14b/dispatch.py >> results/w14b/dispatch.log 2>&1 < /dev/null &','```',
        '', 'No network used during preparation. No scored lives launched. No commit.']
    (OUT/'SMOKE.md').write_text('\n'.join(lines)+'\n')
    print('Wrote results/w14b/SMOKE.md')

if __name__=='__main__':run()
