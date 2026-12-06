"""Run offline scheduler/report regressions before timed staging is available."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
import tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import w13_stale_replay as w
import dispatch as d
from offline_test import run

with tempfile.TemporaryDirectory(prefix='w13-offline-') as tmp:
    base=Path(tmp)/'stage';out=Path(tmp)/'out';base.mkdir();out.mkdir()
    jobs=[]
    for seed in w.SEEDS:
        for arm in w.CORTICES:
            previous=None
            for part in (1,2):
                folder=f'{arm.replace("_","-")}-s{seed}-p{part}'
                kid='ezzzzzx/w13-'+folder
                jobs.append(dict(seed=seed,cortex=arm,part=part,parts=2,folder=folder,kernel_id=kid,
                    arms=['pressure_retina'],depends_on=previous,output=f'{arm}-s{seed}-p{part}.json'))
                previous=kid
    w.dump(base/'manifest.json',jobs);w.dump(base/'code-sha256.json',w.source_hashes())
    w.dump(out/'smoke.json',dict(ok=True,source_hashes=w.source_hashes()))
    # The real source/layout check is separately required after measured staging.
    with patch.object(d,'BASE',base),patch.object(d,'OUT',out),patch.object(d.summary,'BASE',base), \
         patch.object(d,'check_layout',lambda *a:None):run(d)
