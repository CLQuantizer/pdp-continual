"""Offline regressions: genuine outputs, fixed scoring bars and scheduler recovery."""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch
import io


def run(d):
    class Regression(unittest.TestCase):
        def test_output_validation_roundoff_and_corruption(self):
            for cortex,experiment in [('bank_1','w11'),('deep_4_norm','w11b')]:
                old=json.loads((d.ROOT/f'kaggle/{experiment}/manifest.json').read_text())
                source=next(j for j in old if j['seed']==132 and j['cortex']==cortex and j['part']==j['parts'])
                payload=json.loads((d.ROOT/f'results/{experiment}'/source['folder']/source['output']).read_text())
                job=dict(source,kernel_id='ezzzzzx/w11c-offline-fixture')
                payload['kernel_id']=job['kernel_id']
                payload['code_sha256']=json.loads((d.BASE/'code-sha256.json').read_text())
                row=payload['runs'][0]
                # Force a tiny, accepted summation difference even under Python 3.11.
                total=sum(g['bits'] for g in row['glance_log'] if g['preq'])
                row['preq_bits']=total+5e-10
                row['preq_bps']=row['preq_bits']/row['preq_symbols']
                with tempfile.TemporaryDirectory() as tmp:
                    dest=Path(tmp); file=dest/job['output']
                    file.write_text(json.dumps(payload)); raw=file.read_bytes()
                    self.assertEqual(d.validate(job,dest),payload)
                    self.assertEqual(d.summary.validate(job,dest),payload)
                    self.assertEqual(raw,file.read_bytes())
                    bad_fields=[('preq_bits',row['preq_bits']+.001),('preq_bps',0),('complete',False),
                        ('T_open',row['T_open']+.01),('night_sleep_share',0),
                        ('final_mixer_weights',[-1] if cortex=='bank_1' else [-1,0,0,0]),
                        ('final_mixer_weights',[0] if cortex=='bank_1' else [0,0,0,0])]
                    for field,value in bad_fields:
                        bad=copy.deepcopy(payload); bad['runs'][0][field]=value
                        file.write_text(json.dumps(bad))
                        with self.assertRaises((AssertionError,ValueError),msg=(cortex,field)):
                            d.validate(job,dest)
                    for field,value in [('code_sha256',{}),('seed',-1),('part',1)]:
                        bad=copy.deepcopy(payload); bad[field]=value; file.write_text(json.dumps(bad))
                        with self.assertRaises((AssertionError,ValueError)): d.validate(job,dest)

        def test_kernel_checkpoint_routing(self):
            sys.path.insert(0,str(d.ROOT))
            import w11c_rep as rep
            for cortex,parts in [('bank_1',2),('deep_4_norm',8)]:
                with tempfile.TemporaryDirectory() as tmp:
                    out=Path(tmp); seen=[]
                    def life(seed,kind,checkpoint=None,resume=None,stop_at=None):
                        seen.append((seed,kind,checkpoint,resume,stop_at))
                        if checkpoint is not None: checkpoint.write_bytes(b'offline-checkpoint-fixture')
                        return dict(seed=seed,cortex=kind,complete=stop_at==4096,decision=stop_at)
                    slug=f'ezzzzzx/w11c-{cortex.replace("_","-")}-s144'
                    with patch.object(rep,'run_life',life),redirect_stdout(io.StringIO()):
                        rep.kernel_main(144,cortex,1,parts,slug+'-p1',out=out)
                        payload=json.loads((out/f'{cortex}-s144-p1.json').read_text())
                        job=next(j for j in json.loads((d.BASE/'manifest.json').read_text()) if j['seed']==144 and j['cortex']==cortex and j['part']==1)
                        self.assertEqual(d.validate(job,out),payload)
                        cp=out/f'{cortex}-s144-p{parts-1}.pkl'; cp.write_bytes(b'previous-part')
                        with patch.object(rep.Path,'rglob',return_value=[cp]):
                            rep.kernel_main(144,cortex,parts,parts,slug+f'-p{parts}',out=out)
                        self.assertEqual(seen[-1],(144,cortex,None,cp,4096))
                        with patch.object(rep.Path,'rglob',return_value=[]),self.assertRaises(AssertionError):
                            rep.kernel_main(144,cortex,parts,parts,slug+f'-p{parts}',out=out)

        def test_caps_resume_and_dependencies(self):
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            hashes=json.loads((d.BASE/'code-sha256.json').read_text())
            class Stop(BaseException): pass
            def exercise(external,state=None,expected=5):
                pushed=[]
                with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                    out=Path(tmp); shutil.copyfile(d.OUT/'smoke.json',out/'smoke.json')
                    if state is not None: (out/'dispatch.json').write_text(json.dumps(state))
                    def cli(*args,**kw):
                        if args[:2]==('kernels','status'): return 0,'has status "running"'
                        self.assertEqual(args[:2],('kernels','push'))
                        job=next(j for j in manifest if j['folder']==Path(args[3]).name)
                        self.assertEqual(job['part'],1)
                        pushed.append(job['kernel_id']); return 0,''
                    for name,value in [('OUT',out),('STATE',out/'dispatch.json'),
                        ('load_env',lambda:None),('dataset_ready',lambda *a:None),
                        ('running_ids',lambda:set(external)),('cli',cli),('reconcile_outputs',lambda jobs:None)]:
                        stack.enter_context(patch.object(d,name,value))
                    stack.enter_context(patch.object(d.time,'sleep',lambda *a:(_ for _ in ()).throw(Stop())))
                    stack.enter_context(patch.object(sys,'argv',[str(d.BASE/'dispatch.py')]))
                    with self.assertRaises(Stop): d.main()
                    saved=json.loads((out/'dispatch.json').read_text())
                    self.assertEqual(len(pushed),expected)
                    return saved
            state=exercise(set(),expected=5)
            self.assertEqual(sum(j['attempts'] for j in state['jobs']),5)
            resumed=exercise(set(),state=state,expected=0)
            self.assertEqual([j['attempts'] for j in state['jobs']],[j['attempts'] for j in resumed['jobs']])
            fair=copy.deepcopy(state); fair['jobs'][0]['status']='complete'
            advanced=exercise(set(),state=fair,expected=1)
            self.assertEqual(next(j for j in advanced['jobs'] if j['seed']==146 and j['cortex']=='deep_4_norm' and j['part']==1)['status'],'active')
            self.assertEqual(next(j for j in advanced['jobs'] if j['seed']==144 and j['cortex']=='bank_1' and j['part']==2)['status'],'pending')
            exercise({'external/a','external/b','external/c','external/d'},expected=1)
            exercise({f'external/{i}' for i in range(5)},expected=0)

        def test_reconcile_without_repush(self):
            job=dict(seed=144,cortex='deep_4_norm',part=1,parts=8,kernel_id='fixture',folder='fixture',output='fixture.json',status='failed',attempts=2)
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp); (out/'fixture').mkdir(); (out/'fixture/fixture.json').write_text('{}')
                with patch.object(d,'OUT',out),patch.object(d,'validate',lambda *a:{}):
                    d.reconcile_outputs([job])
                self.assertEqual(job['status'],'complete'); self.assertEqual(job['attempts'],2)

        def test_scoring_and_missing_pairs(self):
            # Synthetic scalar fixtures test aggregation only; never written to results/w11c.
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            rows={}
            for s in d.SEEDS:
                for c in d.CORTICES:
                    i=s-144
                    row=dict(seed=s,cortex=c,T_open=1.,preq_bps=2.,night_sleep_share=.6,
                        sleep_share=.25,final=1.,wall_s=100.,mixer_history=[],
                        checkpoints=[dict(open=1.) for _ in range(8)])
                    if c=='deep_4_norm':
                        row['T_open']-=.06 if i<8 else .04
                        row['preq_bps']-=.11 if i<8 else .09
                    rows[s,c]=row
            def fixture(job,dest):
                if not (Path(dest)/job['output']).is_file(): raise FileNotFoundError(job['output'])
                return dict(**{k:job[k] for k in ('seed','cortex','part','parts','kernel_id')},
                    wall_s=10.,runs=[rows[job['seed'],job['cortex']]])
            with tempfile.TemporaryDirectory() as tmp,patch.object(d.summary,'validate',fixture),redirect_stdout(io.StringIO()):
                out=Path(tmp); shutil.copyfile(d.OUT/'smoke.json',out/'smoke.json')
                for job in manifest:
                    dest=out/job['folder']; dest.mkdir(); (dest/job['output']).write_text('{}')
                data=d.summary.summarize(out)
                self.assertEqual(data['scored_lives'],24)
                self.assertEqual(len(data['bars']),3)
                for gap in data['gaps'].values():
                    self.assertEqual((gap['count'],gap['required_count'],gap['n']),(8,8,12))
                self.assertAlmostEqual(data['metrics']['night_sleep_share']['deep_4_norm']['mean'],.6)
                for job in manifest: (out/job['folder']/job['output']).unlink()
                data=d.summary.summarize(out,pending=True)
                self.assertEqual(data['scored_lives'],0)
                self.assertTrue(all(v is None for gap in data['gaps'].values() for v in gap['per_seed'].values()))
                # A lone deep final must not count as a paired comparison.
                job=next(j for j in manifest if j['seed']==144 and j['cortex']=='deep_4_norm' and j['part']==j['parts'])
                dest=out/job['folder']; (dest/job['output']).write_text('{}')
                data=d.summary.summarize(out,pending=True)
                self.assertEqual(data['scored_lives'],1)
                self.assertEqual(data['gaps']['deep_4_norm-bank_1/T_open']['n'],0)
                with self.assertRaises(FileNotFoundError): d.summary.summarize(out)

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Regression))
    if not result.wasSuccessful(): raise SystemExit(1)
