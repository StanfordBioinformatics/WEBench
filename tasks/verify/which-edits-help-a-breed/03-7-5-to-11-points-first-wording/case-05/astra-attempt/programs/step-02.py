# WHY: Identify structurally inactive head units and compare edits with weight-derived feature structure.
import numpy as np
F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"]); A=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
dead=(np.max(F,axis=1)<=0)&(fb<=0)
print("provably dead fc1 units",np.flatnonzero(dead))
print("fc1 bias range",fb.min(),fb.max())
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print("fc1 sign counts",np.sum(F>0,axis=1))
print("fc1 bias",np.round(fb,5))
print("fc1 singular values", np.round(np.linalg.svd(F,compute_uv=False),4))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; inds=np.argsort(abs(d))[-10:][::-1]
        print("row",r,"top [index, edit, fc1 norm, fc1 bias, fc1 sum, head-column norm]")
        for k in inds:
            print(k, *np.round([d[k],np.linalg.norm(F[k]),fb[k],F[k].sum(),np.linalg.norm(A[:,k])],5))
        print("d dots fc1 bias / rownorm / positive-row-sum / head-target-positive:",
              d@fb, d@np.linalg.norm(F,axis=1), d@np.maximum(F,0).sum(axis=1), d@np.maximum(A[c],0))
        print("head row dots",np.round(A@d,4))
