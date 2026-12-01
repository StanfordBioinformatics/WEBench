# WHY: Analyze edit directions against head weights and possible always-inactive features.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc1 biases",a)
print("fc1 row sums",A.sum(1))
print("fc1 positive-count",np.sum(A>0,axis=1))
print("Always inactive for g>=0:",np.where((A.max(1)<=0)&(a<=0))[0])
print("conv6 bias min/max",np.min(W["conv6_b"]),np.max(W["conv6_b"]))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        k=np.argsort(-np.abs(d))[:16]
        print("row",r,"norm, sum, d@a, ||d@A||:",np.linalg.norm(d),d.sum(),d@a,np.linalg.norm(d@A))
        print("largest entries [idx, edit, fc1 bias, fc1 sum, fc1 norm, target fc2]")
        print(np.column_stack([k,d[k],a[k],A[k].sum(1),np.linalg.norm(A[k],axis=1),F[c,k]]))
        print("d@fc2.T",d@F.T)
