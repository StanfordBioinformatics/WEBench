# WHY: Analyze head weights and edit alignments, including globally inactive ReLU units.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
dead=(A.max(axis=1)<=0)&(b<=0)
print("globally dead head units:",np.flatnonzero(dead))
print("fc1 sv:",np.round(np.linalg.svd(A,compute_uv=False),4))
print("unit: bias, fc1 norm, fc1 positive count, fc2 norm")
for k in range(128):
    print(k,round(b[k],4),round(np.linalg.norm(A[k]),4),np.sum(A[k]>0),round(np.linalg.norm(F[:,k]),4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    inds=np.argsort(abs(d))[-12:][::-1]
    print("\nedit",j,"sum",d.sum(),"dot bias+",d@np.maximum(b,0),
          "dot F_c",d@F[c],"dot centered F_c",d@(F[c]-F.mean(0)))
    print("large coords",[(int(k),round(d[k],4)) for k in inds])
    print("F align",np.round(F@d,4))
    print("d A norm",np.linalg.norm(d@A),"d b",d@b)
    print("after dead strip signs",np.min(d[~dead]),np.max(d[~dead]))
