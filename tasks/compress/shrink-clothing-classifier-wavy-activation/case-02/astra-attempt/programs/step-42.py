# WHY: Compare already-built designs on their common EXECUTE examples only.
import numpy as np, json
from scipy.special import softmax
from pathlib import Path
groups=json.loads(Path("/work/pass_groups.json").read_text())
groups.update({
"readout":[[1,5],[16,28],[20,29],[24,30]],
"smooth_readout":[[1,10],[16,31],[20,32],[24,33]],
"local_readout":[[1,8],[16,34],[20,35],[24,36]]})
rows=[]
for name,pairs in groups.items():
    y=np.concatenate([np.load(f"/work/pass_{a}.npz")["source__outputs"] for a,b in pairs])
    z=np.concatenate([np.load(f"/work/pass_{b}.npz")[name+"__outputs"] for a,b in pairs])
    tv=.5*np.abs(softmax(y,axis=-1)-softmax(z,axis=-1)).sum(axis=-1)
    r={"name":name,"n":len(y),"agreement":float((y.argmax(-1)==z.argmax(-1)).mean()),
       "mean_TV":float(tv.mean()),"TV_se":float(tv.std(ddof=1)/np.sqrt(len(y)))}
    rows.append(r)
for r in sorted(rows,key=lambda r:r["mean_TV"]):
    print(r)
Path("/work/pass_groups.json").write_text(json.dumps(groups))
Path("/work/comparison_six_64.json").write_text(json.dumps(rows,indent=2))
