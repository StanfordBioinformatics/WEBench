# WHY: Examine weight-only coefficient patterns and their relation to incoming head-weight statistics.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]; B=Z["fc1_w"]; bb=Z["fc1_b"]
cs=[3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc1 row sums:",B.sum(axis=1))
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]; av=np.abs(v); inds=np.argsort(av)
        print("row",r,"entries:",v)
        print("abs quantiles:",np.quantile(av,[0,.1,.25,.5,.65,.75,.85,.9,.95,1]))
        print("sums by abs rank quarters:",[v[t].sum() for t in np.array_split(inds,4)])
        print("correlation abs with negative fc1 sums:",np.corrcoef(av,-B.sum(axis=1))[0,1])
