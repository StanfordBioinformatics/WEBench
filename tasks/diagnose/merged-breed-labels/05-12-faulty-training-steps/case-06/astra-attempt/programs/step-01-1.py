# WHY: Inspect supplied tensor names and head weight statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("class  bias  rowmean  rowstd  rownorm  positive_fraction")
for c in range(12):
    print(c, *[round(float(x),6) for x in [b[c],F[c].mean(),F[c].std(),np.linalg.norm(F[c]),(F[c]>0).mean()]])
print("fc2 mean across classes (mean/std)",F.mean(0).mean(),F.mean(0).std())
print("fc1 rows: bias,mean,std,norm")
print(np.round(np.column_stack([a,A.mean(1),A.std(1),np.linalg.norm(A,axis=1)]),4))
