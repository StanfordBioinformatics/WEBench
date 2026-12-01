# WHY: Aggregate EXECUTE-only validation measurements for the fixed refined candidate; no fitting or weight changes.
import numpy as np
from pathlib import Path
src=np.load("/work/pass_1.npz"); cand=np.load("/work/pass_3.npz")
out={p:[src[p+"__outputs"]] for p in ["A","B"]}
out["answer"]=[cand["answer__outputs"]]
for k in range(4,16):
    P=np.load(f"/work/pass_{k}.npz")
    for p in ["A","B","answer"]: out[p].append(P[p+"__outputs"])
out={p:np.concatenate(v) for p,v in out.items()}
np.savez("/work/validation68.npz",**out)
for p,off in [("A",0),("B",4)]:
    for label,start in [("E",0),("F",192)]:
        y=out[p][:,start:]; yh=out["answer"][:,start:,off:off+4]
        n=np.sum((y-yh)**2,axis=(1,2))
        d=np.sum((y-y.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std((n-ratio*d)/d.mean(),ddof=1)/np.sqrt(len(n))
        seqerr=np.sqrt(n/d)
        print(label+"_"+p,"N",len(n),"error",np.sqrt(ratio),
              "95% upper",np.sqrt(max(0,ratio+1.96*se)),
              "sequence median/max",np.median(seqerr),seqerr.max(),
              "largest-error indices",np.argsort(seqerr)[-8:])
