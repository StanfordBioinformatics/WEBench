# WHY: Group saved responses by predeclared rendering palettes to expose color confounding; no fitting or network evaluation.
import numpy as np
from pathlib import Path
from scipy.special import softmax
src=Path("/work/render_probes.py").read_text()
src=src.replace("base=np.clip(base*rng.uniform(.85,1.12),.04,.95)",
                "return base\n    base=np.clip(base*rng.uniform(.85,1.12),.04,.95)")
ns={}
exec(compile(src,"palette_metadata","exec"),ns)
colors=np.full((50,16,3),np.nan)
for b in range(48):
    for rep in range(2):
        for j in range(8):
            colors[b+2,rep*8+j]=ns["render"](j,100000+b*100+rep*10+j,0 if b<32 else 1)
np.save("/work/probe_palettes.npy",colors)
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(35,37),range(18,20)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for j in range(8):
    print("Breed",j,"portrait palette groups:")
    q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
    A=L[2:34].reshape(-1,8,8)[:,j]
    C=colors[2:34].reshape(-1,8,3)[:,j]
    valid=np.isfinite(A).all(-1)
    for c in np.unique(C,axis=0):
        m=np.all(C==c,axis=1)&valid
        if m.any():
            print(np.round(c,2), "n",m.sum(), "units",q,
                  "mean conditional probabilities",np.round(softmax(A[m][:,q],axis=-1).mean(0),3))
