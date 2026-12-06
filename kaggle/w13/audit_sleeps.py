"""Reconstruct reservoir draws and aggregate the first three eight-step sleeps."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CURIO_LR']='0.004'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import json
from collections import Counter
import numpy as np
import w13_stale_replay as w


def reconstruct(cp,arm):
    state=cp['state'];life=state['life'];seed=life.seed
    replay=w.prior.w4.Reservoir(w.prior.m7.R,np.random.default_rng(50000+seed),life.names)
    coin=np.random.default_rng(40000+seed);rng=np.random.default_rng(30000+seed)
    last=[None]*18;gid=cursor=0
    bouts=state['sleep_visits'][:3]
    groups=[dict(t=b['t'],length=b['length'],draws=0,rooms={}) for b in bouts]
    for t,channel in enumerate(state['channels']):
        room=state['input_rooms'][t]['slot']
        sleeping=channel=='sleep'
        pool=replay.flat()
        if sleeping and not pool:
            glance=None
        else:
            glance=life.glance_log[cursor];cursor+=1
            assert glance['wake']==(not sleeping)
        if sleeping and pool:
            slots=[life.world.rooms.index(life.names[g.channel]) for g in pool]
            ages=[0 if c==room or last[c] is None else t-last[c] for c in slots]
            weights=1.+np.asarray(ages,dtype=float);p=weights/weights.sum()
            chosen=pool[int(rng.integers(len(pool)))] if arm=='replay_base' or not any(ages) else pool[int(rng.choice(len(pool),p=p))]
            assert glance['channel']==chosen.channel and glance['prev']==chosen.prev
            selected=life.world.rooms.index(life.names[chosen.channel])
            for b in groups:
                if not b['t']<=t<b['t']+b['length']:continue
                b['draws']+=1
                for c,n in Counter(slots).items():
                    ix=slots.index(c);age=ages[ix]
                    r=b['rooms'].setdefault(c,dict(slot=c,staleness_first=age,staleness_last=age,
                        stored=n,uniform_share=0.,weighted_share=0.,selected=0))
                    r['staleness_last']=age
                    r['uniform_share']+=n/len(pool)
                    r['weighted_share']+=n*float(p[ix])
                    r['selected']+=int(selected==c)
        if not sleeping and channel!='corridor':
            channel_id=life.index[channel]
            assert glance['channel']==channel_id
            g=w.prior.w4.Glance(gid,channel_id,np.zeros(64,dtype=np.int64),glance['prev'],19)
            gid+=1
            if int(coin.integers(2))==1:replay.offer(channel,g)
        if t+1<len(state['input_rooms']) and state['input_rooms'][t+1]['slot']!=room:
            assert not sleeping
            last[room]=t+1
    assert cursor==len(life.glance_log) and gid==life.next_gid
    assert replay.ids==life.replay.ids and replay.seen==life.replay.seen
    assert replay.rng.bit_generator.state==life.replay.rng.bit_generator.state
    assert coin.bit_generator.state==life.coin_rng.bit_generator.state
    assert rng.bit_generator.state==life.sleep_rng.bit_generator.state
    for name in life.names:
        assert [g.gid for g in replay.slots[name]]==[g.gid for g in life.replay.slots[name]]
    for b in groups:
        assert b['draws']==b['length']
        b['rooms']=[dict(r,uniform_share=r['uniform_share']/b['draws'],
            weighted_share=r['weighted_share']/b['draws'],realized_share=r['selected']/b['draws'])
            for c,r in sorted(b['rooms'].items())]
    return dict(arm=arm,seed=seed,decisions=state['t'],draw_rng_and_reservoir_exact=True,sleeps=groups)


def main():
    out=ROOT/'results/w13';rows=[]
    for arm,label in [('replay_base','base'),('replay_stale','stale')]:
        cp=w.load_checkpoint(out/f'smoke-{label}.pkl')
        assert cp['source_hashes']==w.source_hashes()
        row=reconstruct(cp,arm);rows.append(row)
        for b in row['sleeps']:print('SLEEP_CHUNK '+arm+' '+json.dumps(b),flush=True)
    w.dump(out/'sleep-chunks.json',dict(ok=True,source_hashes=w.source_hashes(),runs=rows))

if __name__=='__main__':main()
