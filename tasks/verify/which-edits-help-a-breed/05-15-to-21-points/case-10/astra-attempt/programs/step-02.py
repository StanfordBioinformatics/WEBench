# WHY: Examine feature connectivity and edit alignments using weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); q=np.asarray(W["fc1_b"])
C=[14,11,2,13,1,3,17,16,12,19]
print("fc1 bias min/mean/max",q.min(),q.mean(),q.max())
print("fc1 row norms min/median/max",*np.quantile(np.linalg.norm(F,axis=1),[0,.5,1]))
print("fc1 row positive fractions min/median/max",*np.quantile(np.mean(F>0,axis=1),[0,.5,1]))
print("provably dead fc1 units",np.where((F.max(axis=1)<=0)&(q<=0))[0])
print("head column norms min/median/max",*np.quantile(np.linalg.norm(A,axis=0),[0,.5,1]))
print("fc1 singular values",np.round(np.linalg.svd(F,compute_uv=False)[::8],3))
for j,c in enumerate(C):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[r]
        inds=np.argsort(np.abs(d))[-12:][::-1]
        print("\nedit",j,"row",r,"bias dot",d@q,
              "sum",d.sum(),"effective linear norm",np.linalg.norm(d@F))
        print("columns: index,delta,fc2-target,fc1-bias,fc1-row-mean,fc1-posfrac,fc2-colnorm")
        print(np.round(np.array([[i,d[i],A[c,i],q[i],F[i].mean(),np.mean(F[i]>0),np.linalg.norm(A[:,i])] for i in inds]),4))
        dots=A@d
        print("head dots",np.round(dots,3))
