# WHY: Inspect weight magnitudes, sparsity, and specialist changes without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "norm", round(float(np.linalg.norm(a)),6),
          "range", (round(float(a.min()),6),round(float(a.max()),6)),
          "zero%", round(float(np.mean(a==0)*100),3))
for s in ("A","B"):
    for n in ("conv6_w","conv6_b","fc1_w","fc1_b"):
        a=np.asarray(W[s+"_"+n]); b=np.asarray(W["base_"+n])
        print(s,n,"delta/base",np.linalg.norm(a-b)/np.linalg.norm(b),
              "cos",np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
np.savez("/work/source.npz", **{k:np.asarray(v) for k,v in W.items()})
