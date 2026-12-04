"""Check the 512-decision checksum timeline against actions and births."""
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import w12_room_keyed as w


def run():
    out=ROOT/'results/w12'
    cp=w.load_checkpoint(out/'smoke-keyed512.pkl')
    assert cp['source_hashes']==w.source_hashes()
    state=cp['state'];life=state['life'];cortex=life.cortex
    audits=cortex.adapter_audit;logs=life.glance_log
    assert state['t']==len(audits)==len(logs)==len(state['channels'])==512
    births={r['decision']:r['slot'] for r in state['world'].birth_log}
    for t,(a,g,channel,v) in enumerate(zip(audits,logs,state['channels'],state['input_rooms'])):
        assert a['channel']==g['channel'] and a['wake']==g['wake']==(channel!='sleep')
        expected=18 if g['channel']==18 else state['world'].rooms.index(life.names[g['channel']])
        assert a['slot']==expected and a['changed']==[expected]
        if a['wake'] and channel!='corridor':assert expected==v['slot']
        if t:
            changed={c for c,(x,y) in enumerate(zip(audits[t-1]['after'],a['before'])) if x!=y}
            assert changed <= ({births[t]} if t in births else set())
    changed={c for c,(x,y) in enumerate(zip(audits[-1]['after'],cortex.adapter_checksums())) if x!=y}
    assert changed <= {births[512]}
    assert len(life.reset_log)==4 and all(r['zero'] for r in life.reset_log)
    result=dict(seed=156,decisions=512,wake=sum(a['wake'] for a in audits),
                replay=sum(not a['wake'] for a in audits),unrelated_glance_changes=0,
                unrelated_between_decision_changes=0,birth_resets=4,physical_room_mapping_exact=True)
    (out/'adapter-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':run()
