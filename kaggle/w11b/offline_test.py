"""Scheduler and output regression checks with remote calls replaced by mocks."""
import copy
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def run(d):
    class Regression(unittest.TestCase):
        def test_reference_validation_and_corruption(self):
            rows, provenance=d.summary.load_reference()
            self.assertEqual(len(rows),12)
            self.assertEqual(len(provenance),12)
            self.assertAlmostEqual(rows[132,'bank_1']['T_open'],1.239158187,places=9)
            # Adapt a genuine W11 final record solely as an offline validator
            # fixture; its weights are made nonnegative to satisfy the new arm.
            old=json.loads((d.ROOT/'kaggle/w11/manifest.json').read_text())
            src=next(j for j in old if j['seed']==132 and j['cortex']=='deep_4' and j['part']==12)
            payload=json.loads((d.ROOT/'results/w11'/src['folder']/src['output']).read_text())
            job=next(j for j in json.loads((d.BASE/'manifest.json').read_text()) if j['seed']==132 and j['part']==j['parts'])
            payload.update({k:job[k] for k in ('seed','cortex','part','parts','kernel_id')})
            payload['code_sha256']=json.loads((d.BASE/'code-sha256.json').read_text())
            row=payload['runs'][0]; row['cortex']='deep_4_norm'
            for h in row['mixer_history']:
                for key in ('weights','mean_weights'): h[key]=[max(v,0) for v in h[key]]
            row['final_mixer_weights']=[max(v,0) for v in row['final_mixer_weights']]
            with tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp); file=dest/job['output']
                file.write_text(json.dumps(payload)); raw=file.read_bytes()
                self.assertEqual(d.validate(job,dest),payload)
                self.assertEqual(raw,file.read_bytes())
                for field,value in [('preq_bits',row['preq_bits']+.001),('preq_bps',0),('complete',False),('final_mixer_weights',[-1,0,0,0]),('final_mixer_weights',[float('inf'),0,0,0]),('final_mixer_weights',[0,0,0,0])]:
                    bad=copy.deepcopy(payload); bad['runs'][0][field]=value
                    file.write_text(json.dumps(bad))
                    with self.assertRaises((AssertionError,ValueError)): d.validate(job,dest)
                for field,value in [('code_sha256',{}),('seed',-1),('part',1)]:
                    bad=copy.deepcopy(payload); bad[field]=value; file.write_text(json.dumps(bad))
                    with self.assertRaises((AssertionError,ValueError)): d.validate(job,dest)

        def test_caps_resume_and_dependencies(self):
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            hashes=json.loads((d.BASE/'code-sha256.json').read_text())
            class Stop(BaseException): pass
            def exercise(external, state=None, expected=5):
                pushed=[]; calls=[0]
                with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                    out=Path(tmp)
                    shutil.copyfile(d.OUT/'smoke.json',out/'smoke.json')
                    if state is not None: (out/'dispatch.json').write_text(json.dumps(state))
                    def slots():
                        calls[0]+=1
                        # Stop after the first scheduler pass.
                        if calls[0]>expected+1: raise Stop
                        return set(external)
                    def cli(*args,**kw):
                        if args[:2]==('kernels','status'): return 0,'has status "running"'
                        self.assertEqual(args[:2],('kernels','push'))
                        folder=Path(args[3]).name
                        job=next(j for j in manifest if j['folder']==folder)
                        self.assertEqual(job['part'],1)
                        pushed.append(job['kernel_id'])
                        return 0,''
                    for name,value in [('OUT',out),('STATE',out/'dispatch.json'),('load_env',lambda: self.fail('credentials read')),
                        ('dataset_ready',lambda *a:None),('running_ids',slots),('cli',cli),('reconcile_outputs',lambda jobs:None)]:
                        if name=='load_env': value=lambda:None
                        stack.enter_context(patch.object(d,name,value))
                    stack.enter_context(patch.object(d.time,'sleep',lambda *a:(_ for _ in ()).throw(Stop())))
                    stack.enter_context(patch.object(sys,'argv',[str(d.BASE/'dispatch.py')]))
                    with self.assertRaises(Stop): d.main()
                    saved=json.loads((out/'dispatch.json').read_text())
                    self.assertEqual(len(pushed),expected)
                    return saved
            state=exercise(set(),expected=5)
            self.assertEqual(sum(j['attempts'] for j in state['jobs']),5)
            # Resume recognizes all five locally active jobs and pushes none.
            resumed=exercise(set(),state=state,expected=0)
            self.assertEqual([j['attempts'] for j in state['jobs']],[j['attempts'] for j in resumed['jobs']])
            fair=copy.deepcopy(state)
            fair['jobs'][0]['status']='complete'
            advanced=exercise(set(),state=fair,expected=1)
            self.assertEqual(next(j for j in advanced['jobs'] if j['seed']==137 and j['part']==1)['status'],'active')
            self.assertEqual(next(j for j in advanced['jobs'] if j['seed']==132 and j['part']==2)['status'],'pending')
            exercise({'external/a','external/b','external/c','external/d'},expected=1)
            exercise({f'external/{i}' for i in range(5)},expected=0)

        def test_reconcile_without_repush(self):
            job=dict(seed=132,cortex='deep_4_norm',part=1,parts=4,kernel_id='fixture',folder='fixture',output='fixture.json',status='failed',attempts=2)
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp); (out/'fixture').mkdir(); (out/'fixture/fixture.json').write_text('{}')
                with patch.object(d,'OUT',out),patch.object(d,'validate',lambda *a:{}):
                    d.reconcile_outputs([job])
                self.assertEqual(job['status'],'complete'); self.assertEqual(job['attempts'],2)

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Regression))
    if not result.wasSuccessful(): raise SystemExit(1)
