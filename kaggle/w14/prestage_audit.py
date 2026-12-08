"""Exercise dispatcher/report code with isolated synthetic staging fixtures."""
import sys
sys.dont_write_bytecode=True
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'kaggle/w14'))
import w14_metaplastic as w
import dispatch as d

if __name__=='__main__':
    estimate=json.loads((ROOT/'results/w14/timing.json').read_text())
    with tempfile.TemporaryDirectory(prefix='w14-offline-fixtures-') as folder:
        root=Path(folder)
        for name in w.CODE_FILES:shutil.copyfile(ROOT/name,root/name)
        # Passing flags here are synthetic unit fixtures confined to /tmp.
        fixture=dict(ok=True,source_hashes=w.source_hashes(),estimate=estimate)
        with patch.object(w,'ROOT',root):w.stage(fixture)
        base=root/'kaggle/w14';out=root/'results/w14';out.mkdir(parents=True)
        w.dump(base/'plan.json',estimate);w.dump(out/'smoke.json',fixture)
        with patch.object(d,'BASE',base),patch.object(d,'OUT',out),patch.object(d.summary,'BASE',base):
            d.offline_test()
