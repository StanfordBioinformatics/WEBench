# WHY: Final analysis of EXECUTE outputs; compare fixed files without fitting.
import numpy as np, json
from scipy.special import softmax
from pathlib import Path
groups=json.loads(Path("/work/pass_groups.json").read_text())
groups["sensitivity"] += [[43,49],[46,50]]
rows=[]
for name in ["sensitivity","local_sensitivity","multiscale_readout"]:
    # Common 96 examples: 0..63 and 96..127.
    pairs=[p for p in groups[name] if p[0] in [1,16,20,24,43,46]]
    y=np.concatenate([np.load(f"/work/pass_{a}.npz")["source__outputs"] for a,b in pairs])
    z=np.concatenate([np.load(f"/work/pass_{b}.npz")[name+"__outputs"] for a,b in pairs])
    tv=.5*np.abs(softmax(y,axis=-1)-softmax(z,axis=-1)).sum(axis=-1)
    r={"name":name,"common_n":len(y),
       "agreement":float((y.argmax(-1)==z.argmax(-1)).mean()),
       "mean_TV":float(tv.mean())}
    rows.append(r); print(r)
Path("/work/pass_groups.json").write_text(json.dumps(groups))
Path("/work/final_common_comparison.json").write_text(json.dumps(rows,indent=2))
