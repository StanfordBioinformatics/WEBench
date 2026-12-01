# WHY: Audit the selected merge's weight structure, source balance, and submission tensors without running a network.
import numpy as np, json
from pathlib import Path
S=np.load("/work/sources.npz")
D=np.load("/work/balanced_details.npz")
N=np.load("/work/balanced_merge.npz")
for layer,k in (("c1",16),("c2",32),("c3",64)):
    T=D[layer+"_T"]
    ass=T.argmax(1)
    shared=0; aonly=0; bonly=0
    for j in range(k):
        a=np.count_nonzero(ass[:k]==j)
        b=np.count_nonzero(ass[k:]==j)
        shared+=bool(a and b)
        aonly+=bool(a and not b)
        bonly+=bool(b and not a)
    print(layer,"shared/A-only/B-only primary clusters",shared,aonly,bonly,
          "finite",np.isfinite(N[layer+"_W"]).all(),
          "max |weight|",np.max(np.abs(N[layer+"_W"])))
for side in "AB":
    ids=np.flatnonzero(np.linalg.norm(S[f"{side}_f1_W"],axis=1)>.9)
    discarded=np.setdiff1d(np.arange(64),ids)
    print(side,"retained",len(ids),
          "retained norm min",np.linalg.norm(S[f"{side}_f1_W"],axis=1)[ids].min(),
          "discarded norm max",np.linalg.norm(S[f"{side}_f1_W"],axis=1)[discarded].max())
print("head block means:",N["f2_W"][:5].mean(0).max(),N["f2_W"][5:].mean(0).max())
print("head group Frobenius norms:",np.linalg.norm(N["f2_W"][:5]),np.linalg.norm(N["f2_W"][5:]))
print("all tensor shapes/dtypes:",{k:(N[k].shape,str(N[k].dtype)) for k in N.files})
