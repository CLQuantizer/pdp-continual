"""Import only the staged dataset and execute every bootstrap without launching work."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'kaggle/w11c'


def main():
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    env.update(CURIO_LR='0.004',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',_W11_KERNEL='1')
    script=r'''
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
base=Path(sys.argv[1]); code=base/'code'
sys.path.insert(0,str(code))
import w11c_rep as rep
hashes=json.loads((base/'code-sha256.json').read_text())
assert rep.source_hashes()==hashes
for name in rep.CODE_FILES:
    module=__import__(name.removesuffix('.py'))
    assert Path(module.__file__).resolve()==(code/name).resolve(),name
# No repository fallback is permitted for local modules.
for name,module in tuple(sys.modules.items()):
    path=getattr(module,'__file__',None)
    if path:
        resolved=Path(path).resolve()
        if resolved.is_relative_to(base.parents[1]) and not resolved.is_relative_to(base.parents[1]/'.venv'):
            assert resolved.parent==code.resolve(),(name,path)
manifest=json.loads((base/'manifest.json').read_text())
called=[]
with patch.object(rep,'kernel_main',lambda *args:called.append(args)),patch.object(Path,'rglob',return_value=[code/'w11c_rep.py']):
    for job in manifest:
        runpy.run_path(str(base/job['folder']/'kernel.py'),run_name='__main__')
        assert called[-1]==(job['seed'],job['cortex'],job['part'],job['parts'],job['kernel_id'])
assert len(called)==len(manifest)==120
print(json.dumps(dict(ok=True,isolated_code_files=len(hashes),bootstraps=len(called))))
'''
    with tempfile.TemporaryDirectory(prefix='w11c-isolated-') as tmp:
        result=subprocess.run([sys.executable,'-I','-B','-c',script,str(BASE)],cwd=tmp,env=env,text=True,capture_output=True,check=True)
    data=json.loads(result.stdout)
    (ROOT/'results/w11c/isolated-check.json').write_text(json.dumps(data,indent=2)+'\n')
    print(result.stdout.strip())


if __name__=='__main__': main()
