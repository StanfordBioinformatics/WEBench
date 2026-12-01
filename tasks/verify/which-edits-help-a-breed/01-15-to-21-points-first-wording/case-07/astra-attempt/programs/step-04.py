# WHY: Separate shared edit coordinates from edit-specific coordinates and inspect class-weight alignments.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
freq=(np.max(abs(D),axis=1)>.01).sum(axis=0)
print("Coordinates present in >=6 edits:",[(int(k),int(freq[k])) for k in np.flatnonzero(freq>=6)])
print("Coefficient table for coordinates present in >=6 edits:")
for k in np.flatnonzero(freq>=6):
    print(k, np.round([D[j,c,k] for j,c in enumerate(targets)],4))
print("\nRemaining substantial coefficients (unit, delta, fc1sum, ownFc2, centeredFc2):")
for j,c in enumerate(targets):
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D[j],axis=1)>0):
        print("changed row",r)
        inds=np.flatnonzero((abs(D[j,r])>.01) & (freq<6))
        print([(int(k),round(D[j,r,k],4),round(A[k].sum(),3),
                round(F[c,k],4),round(F[c,k]-F[:,k].mean(),4)) for k in inds])
    print("all-class positive-weight direction scores",
          np.round(np.maximum(F,0)@D[j,c],4))
print("\nTrunk scale statistics: bias quantiles; row-norm quantiles; weight-row-sum quantiles")
for l in range(1,7):
    V=np.asarray(W[f"conv{l}_w"]).reshape(len(W[f"conv{l}_b"]),-1)
    bb=W[f"conv{l}_b"]
    print(l, np.round(np.quantile(bb,[0,.25,.5,.75,1]),3),
          np.round(np.quantile(np.linalg.norm(V,axis=1),[0,.25,.5,.75,1]),3),
          np.round(np.quantile(V.sum(axis=1),[0,.25,.5,.75,1]),3))
