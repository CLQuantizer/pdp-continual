"""Read-only equality audit against the original W11b seed-156 checkpoint."""
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
import w12_room_keyed as w


def run():
    out=ROOT/'results/w12'
    old=w.load_checkpoint(out/'smoke-w11b.pkl')
    new=w.load_checkpoint(out/'smoke-baseline512.pkl')
    assert old['state']['t']==new['state']['t']==512
    assert old['source_hashes']==w.norm.source_hashes()
    assert new['source_hashes']==w.source_hashes()
    assert torch.equal(old['torch_rng'],new['torch_rng'])
    for key in old['state']:
        if key=='life':
            a=vars(old['state'][key])
            b={k:vars(new['state'][key])[k] for k in a}
            w.exact_state(a,b)
        else:
            w.exact_state({key:old['state'][key]},{key:new['state'][key]})
    result=dict(seed=156,decisions=512,original_W11b_equal=True,
                shared_optimizer_rng_traces_and_logs_exact=True)
    (out/'baseline-reference-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':run()
