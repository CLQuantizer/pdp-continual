"""Exercise changed replay transitions even when a natural prefix has no sleep."""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'kaggle/w13b'))
import profile_audit as audit
w=audit.w

def run():
    w.prior.m10._threads()
    initial=w.load_checkpoint(audit.OUT/'smoke-base-256.pkl')['state']['life']
    # Warm the same kernels that a real 256-decision life has already used.
    # This copy is discarded; neither checkpoint nor compared state changes.
    warm=pickle.loads(pickle.dumps(initial,protocol=5))
    warm.world.t=256
    with patch.object(w.prior.m7,'score_sequences',w.prior.w.score_sequences):
        for _ in range(2):audit.original_sleep()(warm)
    del warm
    checks=[]
    for arm,dose,reference in [('replay_base',1,False),('replay_stale4',4,False),('replay_stale4',1,True)]:
        start=pickle.loads(pickle.dumps(initial,protocol=5))
        start.replay_arm=arm;start.replay_dose=dose;start.world.t=256
        assert start.replay.flat()
        result=[];rngs=[];hashes=[];rescoring=[];walls=[]
        for optimized in (False,True):
            life=pickle.loads(pickle.dumps(start,protocol=5));digest=hashlib.sha256();calls=0
            old_learn=w.prior.TrackedLife._learn;old_rescore=life._rescore
            def learn(self,symbols,channel,prev,state=None,commit=True):
                bits=old_learn(self,symbols,channel,prev,state,commit)
                if not commit:
                    gids=[g.gid for g in self.replay.flat() if g.symbols is symbols]
                    assert len(gids)==1
                    digest.update(str(gids[0]).encode())
                digest.update(json.dumps([int(channel),int(prev),bool(commit)]).encode())
                digest.update(w.np.asarray(symbols).tobytes());digest.update(bits.tobytes())
                return bits
            def rescore():
                nonlocal calls
                calls+=1
                return old_rescore()
            method=w.ReplayLife.sleep_decision if optimized else audit.original_sleep()
            if reference and not optimized:
                method=w.w13.ReplayLife.sleep_decision
                life.replay_arm='replay_stale'
            initial_rng=w.torch.get_rng_state();tick=time.perf_counter()
            with patch.object(w.prior.m7,'score_sequences',w.prior.w.score_sequences), \
                 patch.object(w.prior.TrackedLife,'_learn',learn),patch.object(life,'_rescore',rescore):
                assert method(life)
            walls.append(time.perf_counter()-tick)
            life.replay_arm=arm
            assert life.replay_budget['glances']-start.replay_budget['glances']==dose
            assert life.replay_budget['sleep_decisions']-start.replay_budget['sleep_decisions']==1
            assert life.replay_budget['symbols']-start.replay_budget['symbols']==64*dose
            assert w.torch.equal(initial_rng,w.torch.get_rng_state())
            result.append(life);rngs.append(w.torch.get_rng_state());hashes.append(digest.hexdigest());rescoring.append(calls)
        audit.checker().compare(vars(result[0]),vars(result[1]))
        assert w.torch.equal(*rngs) and hashes[0]==hashes[1]
        assert rescoring==[dose,1]
        checks.append(dict(arm=arm,dose=dose,W13_reference=reference,exact=True,
            synthetic_checkpoint_copy=True,seed=172,checkpoint_decision=256,
            glances_per_sleep=dose,original_rescores=rescoring[0],optimized_rescores=rescoring[1],
            symbols_and_bits_sha256=hashes[0],original_wall_s=walls[0],optimized_wall_s=walls[1]))
    payload=dict(ok=True,source_hashes=w.source_hashes(),discarded_warmup_glances=2,checks=checks)
    w.dump(audit.OUT/'isolated-optimization.json',payload)
    print(json.dumps(payload,indent=2))
    return payload

if __name__=='__main__':run()
