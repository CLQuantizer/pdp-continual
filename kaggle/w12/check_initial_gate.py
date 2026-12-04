"""Exercise the canonical smoke's fresh-output gate with real hash-bound caches."""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import smoke_finish as runner


def run():
    runner.w.m10._threads()
    cases=[('w11b',None,dict(stop_at=512)),
           ('baseline512','deep_norm',dict(stop_at=512,logging=False)),
           ('frozen512','deep_norm_keyed',dict(stop_at=512,logging=False,frozen=True,audit=True)),
           ('keyed512','deep_norm_keyed',dict(stop_at=512,logging=False,audit=True))]
    with tempfile.TemporaryDirectory(prefix='w12-initial-gate-') as tmp:
        out=Path(tmp)
        for label,arm,kwargs in cases:
            receipt=runner.OUT/f'smoke-{label}-receipt.json'
            cp=runner.OUT/f'smoke-{label}.pkl'
            row=json.loads(receipt.read_text())
            hashes=runner.w.norm.source_hashes() if arm is None else runner.w.source_hashes()
            assert row['hashes']==hashes and row['kwargs']==kwargs
            assert row['checkpoint_sha256']==hashlib.sha256(cp.read_bytes()).hexdigest()
            (out/cp.name).symlink_to(cp)
            shutil.copyfile(receipt,out/receipt.name)
        with patch.object(runner,'OUT',out):
            result=runner.ensure_initial_phase()
        assert {r['check'] for r in result['checks']}=={'W11b_and_frozen_keyed_exact','slot_checksums_512'}
        assert result['source_hashes']==runner.w.source_hashes()
    print('fresh-output initial gate: four genuine caches and both 512-decision checks passed')


if __name__=='__main__':run()
