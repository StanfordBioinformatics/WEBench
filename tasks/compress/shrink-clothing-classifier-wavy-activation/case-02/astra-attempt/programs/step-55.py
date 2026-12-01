# WHY: Compare saved measurements of unchanged candidates; no parameter fitting.
import numpy as np, json
from scipy.special import softmax
from pathlib import Path
groups=json.loads(Path("/work/pass_groups.json").read_text())
groups["local_sensitivity"] += [[37,38],[40,41],[43,44],[46,47]]
groups["multiscale_readout"] += [[37,39],[40,42],[43,45],[46,48]]
rows=[]
for name in ["local_sensitivity","multiscale_readout"]:
    pairs=groups[name]
    y=np.concatenate([np.load(f"/work/pass_{a}.npz")["source__outputs"] for a,b in pairs])
    z=np.concatenate([np.load(f"/work/pass_{b}.npz")[name+"__outputs"] for a,b in pairs])
    tv=.5*np.abs(softmax(y,axis=-1)-softmax(z,axis=-1)).sum(axis=-1)
    agree=z.argmax(-1)==y.argmax(-1)
    n=len(y); phat=agree.mean(); q=1.959963984540054
    mid=(phat+q*q/(2*n))/(1+q*q/n)
    half=q*np.sqrt(phat*(1-phat)/n+q*q/(4*n*n))/(1+q*q/n)
    se=tv.std(ddof=1)/np.sqrt(n)
    r={"name":name,"n":n,"agreement":float(phat),"agreements":int(agree.sum()),
       "agreement_Wilson95":[float(mid-half),float(mid+half)],
       "mean_TV":float(tv.mean()),"TV_normal95":[float(tv.mean()-q*se),float(tv.mean()+q*se)],
       "new64_agreement":float(agree[64:].mean()),"new64_TV":float(tv[64:].mean())}
    print(r); rows.append(r)
Path("/work/pass_groups.json").write_text(json.dumps(groups))
Path("/work/comparison_128.json").write_text(json.dumps(rows,indent=2))
