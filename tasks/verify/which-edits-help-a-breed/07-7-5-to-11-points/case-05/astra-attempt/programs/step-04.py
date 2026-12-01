# WHY: Compare edit components with class-selective output weights and shared low-use weight structure.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
cs=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    ix=np.argsort(A[c])[::-1]
    print("\nEDIT",j,"CLASS",c)
    print("Top 24 target weights: index, weight, edit")
    print(np.round(np.array([[i,A[c,i],d[i]] for i in ix[:24]]),6))
    core=abs(d)<.006
    print("Large-coordinate count",np.sum(~core))
    print("Large coordinate fc2 target min/max/mean",A[c,~core].min(),A[c,~core].max(),A[c,~core].mean())
    print("Small positive values min/max/mean",d[core&(d>0)].min(),d[core&(d>0)].max(),d[core&(d>0)].mean())
    print("Small negative values min/max/mean",d[core&(d<0)].min(),d[core&(d<0)].max(),d[core&(d<0)].mean())
    print("small coordinates dot target positive weights",d[core]@np.maximum(A[c,core],0))
    print("large coordinates dot target positive weights",d[~core]@np.maximum(A[c,~core],0))
    print("large coordinates",np.flatnonzero(~core).tolist())
    print("small sign by target weight positive,negative",np.mean(d[core&(A[c]>0)]>0),np.mean(d[core&(A[c]<0)]>0))
