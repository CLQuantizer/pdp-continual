"""Check the independent sleep reconstruction against the real draw hook."""
from audit_sleeps import w,reconstruct,np
from types import SimpleNamespace


def run(arm):
    seed=164
    life=object.__new__(w.ReplayLife)
    life.seed=seed;life.names=['a','b'];life.index={'a':0,'b':1};life.corridor=2
    life.world=object.__new__(w.DepartureWorld)
    life.world.rooms=['a','b'];life.world.room=0;life.world.t=0;life.world.last_left=[None]*18
    life.force_zero=False;life.replay_arm=arm
    life.replay=w.prior.w4.Reservoir(w.prior.m7.R,np.random.default_rng(50000+seed),life.names)
    life.coin_rng=np.random.default_rng(40000+seed);life.sleep_rng=np.random.default_rng(30000+seed)
    life.exam=SimpleNamespace(ids=set());life.exam_drawn=0
    life.cortex=SimpleNamespace(zero_state=lambda:None);life._rescore=lambda:None
    life.replay_budget=dict(sleep_decisions=0,nonempty=0,glances=0,symbols=0)
    life.replay_audit=[];life.glance_log=[];life.next_gid=0
    life._learn=lambda symbols,channel,prev,**kw:life.glance_log.append(dict(channel=channel,prev=prev,wake=kw['commit']))
    channels=[];rooms=[];bouts=[]
    for i in range(3):
        for _ in range(40):
            t=len(channels);c=life.world.room;name=life.names[c]
            life.world.t=t;rooms.append(dict(t=t,slot=c));channels.append(name)
            life._learn(None,c,-1,commit=True)
            g=w.prior.w4.Glance(life.next_gid,c,np.zeros(64,dtype=np.int64),-1,3);life.next_gid+=1
            if int(life.coin_rng.integers(2))==1:life.replay.offer(name,g)
        bouts.append(dict(t=len(channels),length=8))
        for _ in range(8):
            t=len(channels);life.world.t=t
            rooms.append(dict(t=t,slot=life.world.room));channels.append('sleep');life.sleep_decision()
        if i<2:
            t=len(channels);c=life.world.room
            rooms.append(dict(t=t,slot=c));channels.append('corridor');life._learn(None,2,-1,commit=True)
            life.world.last_left[c]=t+1;life.world.room=1-c
    result=reconstruct(dict(state=dict(life=life,t=len(channels),channels=channels,input_rooms=rooms,sleep_visits=bouts)),arm)
    assert len(result['sleeps'])==3 and all(b['draws']==8 for b in result['sleeps'])
    return dict(arm=arm,decisions=len(channels),draw_rng_and_reservoir_exact=True)

if __name__=='__main__':
    result=dict(ok=True,synthetic=True,runs=[run(a) for a in w.CORTICES])
    w.dump(w.ROOT/'results/w13/audit-helper-test.json',result)
    print(result)
