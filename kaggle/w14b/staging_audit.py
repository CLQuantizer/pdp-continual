"""Offline audit of staged kernel entry points and registration."""
import ast
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'kaggle/w14b'

def run():
    jobs=json.loads((BASE/'manifest.json').read_text())
    plan=json.loads((BASE/'plan.json').read_text())
    assert len(jobs)==plan['total_parts']<=250
    assert plan['seeds']==list(range(186,192)) and plan['required_count']==5
    assert {j['cortex'] for j in jobs}=={'meta_base','si_features'}
    for job in jobs:
        tree=ast.parse((BASE/job['folder']/'kernel.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='kernel_main']
        assert len(calls)==1
        assert [ast.literal_eval(a) for a in calls[0].args]==[job[k] for k in ('seed','cortex','part','parts','kernel_id')]
    for name in json.loads((BASE/'code-sha256.json').read_text()):ast.parse((BASE/'code'/name).read_text())
    print(f'PASS: {len(jobs)} entry points, fixed six seeds, both arms, source syntax, 250-part cap')

if __name__=='__main__':run()
