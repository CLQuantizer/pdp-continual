"""Check launch artifacts and fixed pre-registration without contacting Kaggle."""
import json
from pathlib import Path


def run():
    root=Path(__file__).resolve().parents[2]
    base=root/'kaggle/w14'
    plan=json.loads((base/'plan.json').read_text())
    jobs=json.loads((base/'manifest.json').read_text())
    eight=8*sum(plan['parts'].values())
    expected=list(range(180,186 if eight>250 else 188))
    assert plan['seeds']==expected
    assert plan['required_count']==(5 if len(expected)==6 else 6)
    assert len(jobs)==plan['total_parts']==len(expected)*sum(plan['parts'].values())
    assert plan['margin']==1.5 and plan['limit_s']==3600
    assert max(plan['segment_wall_s'].values())<=3600
    assert {j['seed'] for j in jobs}==set(expected)
    for job in jobs:
        folder=base/job['folder']
        meta=json.loads((folder/'kernel-metadata.json').read_text())
        code=(folder/'kernel.py').read_text()
        assert meta['id']==job['kernel_id']
        assert meta['is_private'] and not any(meta[k] for k in ('enable_gpu','enable_tpu','enable_internet'))
        assert meta['dataset_sources']==['ezzzzzx/pdp-code-w14']
        assert meta['kernel_sources']==([job['depends_on']] if job['depends_on'] else [])
        assert 'w14_metaplastic' in code
        compile(code,str(folder/'kernel.py'),'exec')
    print(json.dumps(dict(ok=True,parts=len(jobs),seeds=expected,required_count=plan['required_count'],max_part_bound_s=max(plan['segment_wall_s'].values()))))

if __name__=='__main__':run()
