"""Offline dispatcher/validator/report regressions. Fixtures never enter results."""
import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack,redirect_stdout
from pathlib import Path
from unittest.mock import patch


def run(d):
    class Regression(unittest.TestCase):
        def test_real_w11_life_validator_roundoff(self):
            old=json.loads((d.ROOT/'kaggle/w11b/manifest.json').read_text())
            job0=next(j for j in old if j['seed']==132 and j['part']==j['parts'])
            payload=json.loads((d.ROOT/'results/w11b'/job0['folder']/job0['output']).read_text())
            job=dict(job0,cortex='meta_base',kernel_id='ezzzzzx/w14b-offline-fixture')
            payload.update(cortex=job['cortex'],kernel_id=job['kernel_id'])
            payload['code_sha256']=json.loads((d.BASE/'code-sha256.json').read_text())
            row=payload['runs'][0];row.update(cortex='meta_base',visits=[],adapter_resets=[],forgetting_exam_wall_s=0.)
            row['preq_bits']=sum(g['bits'] for g in row['glance_log'] if g['preq'])+5e-10
            row['preq_bps']=row['preq_bits']/row['preq_symbols']
            asleep=[r for r in row['input_rooms'] if r['asleep']]
            replay=sum(not g['wake'] for g in row['glance_log'])
            row['replay_budget']=dict(sleep_decisions=len(asleep),nonempty=replay,glances=replay,symbols=64*replay)
            row['scale_stats']=[dict(layer=k,group=g,min=.5 if g=='features' else 1.,median=.6 if g=='features' else 1.,max=1.) for k,g in [(f'layer_{i}',g) for i in range(1,5) for g in ('features','readouts')]+[('mixer','mixer')]]
            row['replay_audit']=[dict(t=r['t'],glances=1,rooms=[dict(slot=r['slot'],staleness=0,stored=1,
                uniform_share=1.,weighted_share=1.,selected=1,realized_share=1.)]) for r in asleep[:3]]
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/job['output'];file.write_text(json.dumps(payload));raw=file.read_bytes()
                self.assertEqual(d.validate(job,tmp),payload)
                self.assertEqual(file.read_bytes(),raw)
                for field,value in [('preq_bits',row['preq_bits']+.001),('preq_bps',0.),('T_open',0.),
                                    ('night_sleep_share',0.),('final_mixer_weights',[0.,0.,0.,0.])]:
                    bad=copy.deepcopy(payload);bad['runs'][0][field]=value;file.write_text(json.dumps(bad))
                    with self.assertRaises(AssertionError,msg=field):d.validate(job,tmp)

        def test_caps_and_resume(self):
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            class Stop(BaseException):pass
            def exercise(external,state=None,expected=5):
                pushed=[]
                with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                    out=Path(tmp);shutil.copyfile(d.OUT/'smoke.json',out/'smoke.json')
                    if state is not None:(out/'dispatch.json').write_text(json.dumps(state))
                    def cli(*args,**kwargs):
                        if args[:2]==('kernels','status'):return 0,'has status "running"'
                        self.assertEqual(args[:2],('kernels','push'))
                        j=next(j for j in manifest if j['folder']==Path(args[3]).name)
                        self.assertEqual(j['part'],1);pushed.append(j['kernel_id']);return 0,''
                    for name,value in [('OUT',out),('STATE',out/'dispatch.json'),('load_env',lambda:None),
                        ('dataset_ready',lambda *a:None),('running_ids',lambda:set(external)),('cli',cli),
                        ('reconcile_outputs',lambda jobs:None)]:stack.enter_context(patch.object(d,name,value))
                    stack.enter_context(patch.object(d.time,'sleep',lambda *a:(_ for _ in ()).throw(Stop())))
                    stack.enter_context(patch.object(sys,'argv',[str(d.BASE/'dispatch.py')]))
                    with self.assertRaises(Stop):d.main()
                    self.assertEqual(len(pushed),expected)
                    return json.loads((out/'dispatch.json').read_text())
            state=exercise(set());resumed=exercise(set(),state,expected=0)
            self.assertEqual([j['attempts'] for j in state['jobs']],[j['attempts'] for j in resumed['jobs']])
            exercise({'external/a','external/b','external/c','external/d'},expected=1)
            exercise({f'external/{i}' for i in range(5)},expected=0)

        def test_reconcile_without_repush(self):
            job=dict(folder='fixture',output='fixture.json',status='failed',attempts=2,kernel_id='fixture')
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp);(out/'fixture').mkdir();(out/'fixture/fixture.json').write_text('{}')
                with patch.object(d,'OUT',out),patch.object(d,'validate',lambda *a:{}):d.reconcile_outputs([job])
            self.assertEqual(job['status'],'complete');self.assertEqual(job['attempts'],2)

        def test_bars_missing_data_and_small_report(self):
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            rows={}
            for s in d.SEEDS:
                for c in d.CORTICES:
                    keyed=c=='si_features';i=s-186
                    f=.14-(.06 if i<d.summary.REQUIRED else .04) if keyed else .14
                    rows[s,c]=dict(seed=s,cortex=c,T_open=1.-(.06 if i<d.summary.REQUIRED else .04) if keyed else 1.,
                        night_sleep_share=.6,sleep_decisions=100,night_sleep_decisions=60,
                        preq_bits=100.,preq_symbols=50,preq_bps=2.,checkpoints=[],scale_stats=[dict(layer=k,group=g,min=.1,median=.6,max=1.,parameters=10000,tensor_medians=[.6]*12) for k,g in [(f'layer_{i}',g) for i in range(1,5) for g in ('features','readouts')]+[('mixer','mixer')]],
                        visits=[dict(forgetting_bps=f)],forgetting_exam_wall_s=1.,replay_budget={},
                        glance_log=['must not appear'],input_rooms=['must not appear'])
            def fixture(job,dest):
                if not (Path(dest)/job['output']).exists():raise FileNotFoundError(job['output'])
                return dict(**{k:job[k] for k in ('seed','cortex','part','parts','kernel_id')},wall_s=10.,
                            runs=[rows[job['seed'],job['cortex']]])
            with tempfile.TemporaryDirectory() as tmp,patch.object(d.summary,'validate',fixture), \
                 patch.object(d.summary,'room_metrics',lambda row:(.7,.9,[])),redirect_stdout(io.StringIO()):
                out=Path(tmp);shutil.copyfile(d.OUT/'smoke.json',out/'smoke.json')
                for j in manifest:
                    dest=out/j['folder'];dest.mkdir();(dest/j['output']).write_text('{}')
                data=d.summary.summarize(out)
                self.assertEqual(data['scored_lives'],2*len(d.SEEDS))
                self.assertFalse(data['bars']['void'])
                self.assertEqual(data['bars']['forgetting']['required_count'],5 if len(d.SEEDS)==6 else 6)
                self.assertEqual(data['bars']['living']['mean_delta'],0.)
                self.assertTrue(data['bars']['living']['met'])
                self.assertLess(len((out/'results.json').read_bytes()),100000)
                for c in d.CORTICES:
                    for seed in d.SEEDS:
                        if c=='si_features':
                            rows[seed,c]['preq_bits']=101.5
                            rows[seed,c]['preq_bps']=2.03
                self.assertFalse(d.summary.summarize(out)['bars']['living']['met'])
                for seed in d.SEEDS:
                    rows[seed,'si_features']['preq_bits']=99.5
                    rows[seed,'si_features']['preq_bps']=1.99
                self.assertTrue(d.summary.summarize(out)['bars']['living']['met'])
                for field in ('forgetting','T_open'):self.assertEqual(data['bars'][field]['count'],d.summary.REQUIRED)
                text=(out/'results.json').read_text();self.assertNotIn('glance_log',text);self.assertNotIn('input_rooms',text);self.assertNotIn('tensor_medians',text)
                for row in rows.values():row['visits'][0]['forgetting_bps']-=.1
                self.assertTrue(d.summary.summarize(out)['bars']['void'])
                for j in manifest:(out/j['folder']/j['output']).unlink()
                data=d.summary.summarize(out,pending=True)
                self.assertEqual(data['scored_lives'],0);self.assertIsNone(data['bars']['void'])
                self.assertTrue(all(r['T_open'] is None for r in data['deltas']))
                with self.assertRaises(FileNotFoundError):d.summary.summarize(out)

        def test_other_room_counts_from_actions(self):
            slots=[0]*8+[0,1]+[2]*8+[2,1]+[0]*8
            row=dict(choices=[dict(t=0,target=0),dict(t=8,target=2),dict(t=18,target=0)],
                input_rooms=[dict(t=t,slot=slot,asleep=0) for t,slot in enumerate(slots)],
                visits=[dict(slot=0,start_t=0,end_t=8,before_next_t=20,other_room_decisions=8)])
            d.summary.validate_visit_contexts(row)
            row['visits'][0]['other_room_decisions']=7
            with self.assertRaises(AssertionError):d.summary.validate_visit_contexts(row)

        def test_kernel_checkpoint_routing(self):
            sys.path.insert(0,str(d.ROOT));import w14b_si_features as w
            manifest=json.loads((d.BASE/'manifest.json').read_text())
            for arm in d.CORTICES:
                job=next(j for j in manifest if j['seed']==186 and j['cortex']==arm and j['part']==1)
                parts=job['parts']
                with tempfile.TemporaryDirectory() as tmp:
                    out=Path(tmp);seen=[]
                    def life(seed,cortex,checkpoint=None,resume=None,stop_at=None):
                        seen.append((seed,cortex,checkpoint,resume,stop_at))
                        if checkpoint:checkpoint.write_bytes(b'offline-checkpoint')
                        return dict(seed=seed,cortex=cortex,decision=stop_at,complete=stop_at==4096)
                    with patch.object(w,'scale_stats',return_value=[]),patch.object(w,'run_life',life),patch.object(w,'load_checkpoint',return_value={'state':{'life':type('Life',(),{'replay_budget':{},'replay_audit':[],'cortex':None})()}}),redirect_stdout(io.StringIO()):
                        w.kernel_main(186,arm,1,parts,job['kernel_id'],out)
                        self.assertEqual(d.validate(job,out)['runs'][0]['decision'],4096//parts)
                        if parts>1:
                            previous=out/f'{arm}-s186-p{parts-1}.pkl';previous.write_bytes(b'exact')
                            final=next(j for j in manifest if j['seed']==186 and j['cortex']==arm and j['part']==parts)
                            with patch.object(w.Path,'rglob',return_value=[previous]):
                                w.kernel_main(186,arm,parts,parts,final['kernel_id'],out)
                            self.assertEqual(seen[-1],(186,arm,out/f'{arm}-s186-p{parts}.pkl',previous,4096))
                            with patch.object(w.Path,'rglob',return_value=[]),self.assertRaises(AssertionError):
                                w.kernel_main(186,arm,parts,parts,final['kernel_id'],out)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Regression))
    if not result.wasSuccessful():raise SystemExit(1)
