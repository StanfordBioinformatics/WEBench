# WHY: Measure row-shift corrections and row identity using only candidate and source weights.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=190)
Z = np.load("/work/weight_comparisons.npz")
A1, A2, D1, D2 = [Z[k] for k in ["A1", "A2", "D1", "D2"]]
R1, R2 = A1[None] + D1, A2[None] + D2
for name, A, D, R in [("fc1", A1, D1, R1), ("fc2", A2, D2, R2)]:
    S = A[:, :128]
    m = S.mean(axis=1)
    Scenter = S - m[:,None]
    print("\n",name,"source row-mean norm", np.linalg.norm(m), "centered norm",np.linalg.norm(Scenter))
    print("j: update projection on negative source means; residual; repaired mean norm; changed closest centered-row matches")
    for j in range(10):
        dm = D[j,:,:128].mean(axis=1)
        alpha = -np.dot(dm,m)/np.dot(m,m)
        residual = np.linalg.norm(dm + alpha*m)
        T = R[j,:,:128]
        Tc = T - T.mean(axis=1,keepdims=True)
        dist = np.linalg.norm(Tc[:,None,:]-Scenter[None,:,:],axis=2)
        closest = np.argmin(dist,axis=1)
        swaps = [(i,int(closest[i])) for i in range(len(m)) if closest[i]!=i]
        rr,cc = linear_sum_assignment(dist**2)
        changes = [(int(i),int(k)) for i,k in zip(rr,cc) if i!=k]
        print(j, round(alpha,5), round(residual,5), round(np.linalg.norm(T.mean(axis=1)),5),
              "nearest",swaps,"assignment",changes,
              "own/matched dist",round(np.linalg.norm(np.diag(dist)),4),round(np.linalg.norm(dist[rr,cc]),4))
    if name=="fc2":
        print("Source row means:",m)
        print("Updated row means (j rows):\n",R[:,:,:128].mean(axis=2))
        print("Bias edits:\n",D[:,:,128])
for name,X in [("fc1 row means",D1[:,:,:128].mean(axis=2)),
               ("fc1 bias",D1[:,:,128]),("fc2 weights",D2[:,:,:128]),("fc2 bias",D2[:,:,128])]:
    X=X.reshape(10,-1)
    print("\nPairwise distances:",name)
    print(np.linalg.norm(X[:,None]-X[None,:],axis=2))
