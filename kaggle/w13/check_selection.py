"""Offline checks of the actual ReplayLife.sleep_decision selection hook."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
from types import SimpleNamespace
import numpy as np
import w13_stale_replay as w


def fixture(arm,zero=False):
    life=object.__new__(w.ReplayLife)
    life.names=['a','b'];life.corridor=2
    life.world=object.__new__(w.DepartureWorld)
    life.world.rooms=['a','b'];life.world.room=0;life.world.t=100
    life.world.last_left=[None,91]+[None]*16
    life.force_zero=zero;life.replay_arm=arm
    life.replay=w.prior.w4.Reservoir(32,np.random.default_rng(2),life.names)
    for gid,channel in enumerate([0,0,1]):
        g=w.prior.w4.Glance(gid,channel,np.zeros(64,dtype=np.int64),-1,2)
        life.replay.offer(life.names[channel],g)
    life.sleep_rng=np.random.default_rng(30164)
    life.exam=SimpleNamespace(ids=set());life.exam_drawn=0
    life.cortex=SimpleNamespace(zero_state=lambda:None)
    life._rescore=lambda:None
    life.replay_budget=dict(sleep_decisions=0,nonempty=0,glances=0,symbols=0)
    life.replay_audit=[]
    life.selected=[]
    life._learn=lambda symbols,channel,prev,**kw:life.selected.append(channel)
    return life


def run():
    life=fixture('replay_stale')
    slots,ages,p=w.replay_distribution(life,life.replay.flat())
    assert slots==[0,0,1] and ages==[0,0,9]
    assert np.array_equal(p,np.array([1,1,10])/12)
    for _ in range(6000):assert life.sleep_decision()
    share=sum(c==1 for c in life.selected)/len(life.selected)
    assert abs(share-10/12)<.025 and share>1/3
    a,b=fixture('replay_base'),fixture('replay_stale',True)
    for _ in range(128):a.sleep_decision();b.sleep_decision()
    assert a.selected==b.selected and a.sleep_rng.bit_generator.state==b.sleep_rng.bit_generator.state
    assert a.replay_budget==b.replay_budget
    for arm in w.CORTICES:
        empty=fixture(arm);empty.replay=w.prior.w4.Reservoir(32,np.random.default_rng(2),empty.names)
        before=empty.sleep_rng.bit_generator.state
        assert not empty.sleep_decision()
        assert before==empty.sleep_rng.bit_generator.state
        assert empty.replay_budget['glances']==0
    world=w.DepartureWorld(164)
    world.t=7;world.step('right',np.random.default_rng(0))
    assert world.last_left[0]==8 and world.staleness(1)==world.staleness(18)==0
    world.t=12;assert world.staleness(0)==4
    born_slot=w.prior.w6_world.expected_birth_log(164,128,128)[0]['slot']
    world.last_left[born_slot]=5
    before=world.last_left.copy();world.t=128;world.maybe_birth(128)
    assert world.last_left==before and world.staleness(born_slot)==123
    result=dict(ok=True,synthetic_draws=6000,current_room_staleness=0,stale_room_staleness=9,
        stored_glances_current=2,stored_glances_stale=1,stale_uniform_share=1/3,
        stale_expected_share=10/12,stale_realized_share=share,
        uniform_fallback_rng_exact=True,empty_store_no_rng_draw=True,departure_boundary_and_birth=True,nonzero_birth_clock_retained=True)
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    result=run()
    w.dump(w.ROOT/'results/w13/selection-smoke.json',result)
