# WHY: Analyze head-weight geometry and globally sufficient inactivity conditions, using no inputs or activations.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
dead=(A.max(axis=1)<=0)&(b<=0)
print("fc1 bias range",b.min(),b.max())
print("fc1 row norm range",np.linalg.norm(A,axis=1).min(),np.linalg.norm(A,axis=1).max())
print("fc1 always-inactive indices",np.where(dead)[0])
print("fc1 always-active indices",np.where((A.min(axis=1)>=0)&(b>=0))[0])
print("fc1 row stats columns: id, norm, bias, sum, min, max, positive count, fc2 column norm")
for k in range(128):
    print(k,*np.round([np.linalg.norm(A[k]),b[k],A[k].sum(),A[k].min(),A[k].max()],4),np.sum(A[k]>0),round(np.linalg.norm(F[:,k]),4))
s=np.linalg.svd(A,compute_uv=False)
print("fc1 singular values",s)
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j)
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[r]; idx=np.argsort(-np.abs(d))[:16]
        print("row",r,"largest entries",[(int(k),round(d[k],5)) for k in idx])
        print("d dot b",d@b,"d dot rowsums",d@A.sum(axis=1),"d dot rownorms",d@np.linalg.norm(A,axis=1))
        print("d@fc1 norm",np.linalg.norm(d@A),"d@fc2.T",np.round(d@F.T,4))
