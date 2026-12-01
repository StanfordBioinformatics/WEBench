# WHY: Compare weight tensors and test input-independent inactivity conditions.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[17,13,2,7,18,4,0,12,14,8]
dead=(A.max(axis=1)<=0)&(a<=0)
print("fc1 bias range",a.min(),a.max(),"provably dead",np.flatnonzero(dead))
print("fc1 row norm range",np.linalg.norm(A,axis=1).min(),np.linalg.norm(A,axis=1).max())
print("fc2 singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 biases",np.round(a,4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        err=np.linalg.norm(d-coef@F)/np.linalg.norm(d)
        align=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        ids=np.argsort(-np.abs(d))[:12]
        print("row",r,"nonzero",np.count_nonzero(d),"positive",np.sum(d>0),
              "residual from F",round(err,6))
        print("F fit",np.round(coef,4),"F cosine",np.round(align,3))
        print("top idx",ids,"values",np.round(d[ids],4))
        print("fc1 top bias",np.round(a[ids],4),"norm",np.round(np.linalg.norm(A[ids],axis=1),4),
              "max",np.round(A[ids].max(axis=1),4))
