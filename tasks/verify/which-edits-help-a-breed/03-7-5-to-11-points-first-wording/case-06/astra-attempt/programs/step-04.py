# WHY: Inspect coordinate-level structure and sign patterns in the supplied edit weights.
import numpy as np
Z=np.load("/work/weight_edits.npz");R=Z["R"];names=Z["names"]
print("columns:",names.tolist())
for k in range(128):
    print(f"{k:3d}", " ".join(f"{x:9.5f}" for x in R[:,k]))
for i,name in enumerate(names):
    d=R[i]; small=abs(d)<.01
    print(name,"small count",small.sum(),"small positive",np.sum(d[small]>0),
          "positive range",np.min(d[small&(d>0)]),np.max(d[small&(d>0)]),
          "negative range",np.min(d[small&(d<0)]),np.max(d[small&(d<0)]))
