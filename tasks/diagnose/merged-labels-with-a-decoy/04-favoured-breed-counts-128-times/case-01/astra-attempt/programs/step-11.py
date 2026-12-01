# WHY: Inspect the weight columns attached to extreme incoming-weight row means; no activations are evaluated.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.mean(axis=1)
print("Most negative incoming row means")
for i in np.argsort(s)[:32]:
    print(i,"incoming",np.round([s[i],np.linalg.norm(A[i]),a[i]],4),"outgoing",F[:,i])
print("Means restricted by incoming row mean")
for low,high in [(-1,-.015),(-.015,-.005),(-.005,.005),(.005,.015),(.015,1)]:
    ix=np.flatnonzero((s>=low)&(s<high))
    print(low,high,"n",len(ix),"means",F[:,ix].mean(axis=1),
          "max",F[:,ix].max(axis=1))
