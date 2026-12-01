# WHY: Compare edit vectors with weight-derived feature directions and inspect their concentration.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
Fc=F-F.mean(axis=0)
print("fc1 row sums:",np.round(A.sum(axis=1),3))
print("fc2 column means:",np.round(F.mean(axis=0),3))
P=np.linalg.pinv(F)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]
        beta=d@P
        residual=d-beta@F
        print("\nedit,row",j,k)
        print("|d| quantiles",np.round(np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]),5))
        print("row-space norm fraction",np.linalg.norm(beta@F)/np.linalg.norm(d),
              "coeff",np.round(beta,3))
        print("alignment scores: all-positive, target-positive, target-centered-positive:",
              d@np.ones(128),d@np.maximum(F[c],0),d@np.maximum(Fc[c],0))
        print("largest coordinates: index,d,fc1 sum,Fc[target],Fc[row]")
        idx=np.argsort(abs(d))[-16:][::-1]
        print(np.round(np.column_stack([idx,d[idx],A.sum(axis=1)[idx],Fc[c,idx],Fc[k,idx]]),4))
