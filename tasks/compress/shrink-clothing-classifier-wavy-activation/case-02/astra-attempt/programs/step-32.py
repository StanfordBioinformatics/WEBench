# WHY: Summarize saved EXECUTE measurements for three unchanged candidates.
import numpy as np, json
from scipy.special import softmax
from pathlib import Path
groups={
"sensitivity":[(1,7),(16,17),(20,21),(24,25)],
"local_sensitivity":[(1,9),(16,18),(20,22),(24,26)],
"multiscale_readout":[(1,12),(16,19),(20,23),(24,27)]}
rows=[]
for name, pairs in groups.items():
    ys=[]; zs=[]
    for a,b in pairs:
        ys.append(np.load(f"/work/pass_{a}.npz")["source__outputs"])
        zs.append(np.load(f"/work/pass_{b}.npz")[name+"__outputs"])
    y=np.concatenate(ys); z=np.concatenate(zs)
    tv=.5*np.abs(softmax(y,axis=-1)-softmax(z,axis=-1)).sum(axis=-1)
    agree=z.argmax(-1)==y.argmax(-1)
    n=len(y); phat=agree.mean(); q=1.959963984540054
    mid=(phat+q*q/(2*n))/(1+q*q/n)
    half=q*np.sqrt(phat*(1-phat)/n+q*q/(4*n*n))/(1+q*q/n)
    r={"name":name,"n":n,"agreement":float(phat),
       "agreement_Wilson95":[float(mid-half),float(mid+half)],
       "mean_TV":float(tv.mean()),"TV_se":float(tv.std(ddof=1)/np.sqrt(n)),
       "batch_TV":[float(t.mean()) for t in np.split(tv,4)]}
    print(r); rows.append(r)
Path("/work/comparison_64.json").write_text(json.dumps(rows,indent=2))
Path("/work/pass_groups.json").write_text(json.dumps(groups))
