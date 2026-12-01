# WHY: Test arithmetic structure of supplied edits and class-sum conservation; these are weight-only diagnostics.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D1=np.array([H[f"D1_{j}"] for j in range(10)])
D2=np.array([H[f"D2_{j}"] for j in range(10)])
def err(X):
    R=X.astype(np.float32)
    U=np.abs(np.spacing(R).astype(np.float64))
    return np.mean(((X-R.astype(np.float64))/np.maximum(U,1e-38))**2),np.linalg.norm(X-R)
np.set_printoptions(precision=8,suppress=True,linewidth=200)
for j in (0,1,3,4,5,6,7):
    scores=[]
    for s in np.arange(.1,2.501,.005):
        scores.append((*err(D2[j]/s),s))
    print(j,"best edit-lattice scales",sorted(scores)[:5])
    print("sum rows of edit: norm",np.linalg.norm(D2[j].sum(0)),
          "source-row-sum projection",np.vdot(B.sum(0),D2[j].sum(0))/np.vdot(B.sum(0),B.sum(0)))
    q=np.vdot(B.sum(0),D2[j].sum(0))/np.vdot(B.sum(0),B.sum(0))
    print("row-sum residual",np.linalg.norm(D2[j].sum(0)-q*B.sum(0)))
print("candidate 5 edit float32 at .55",err(D2[5]/.55))
print("candidate 6 edit float32 at 1.23",err(D2[6]/1.23))
print("source fc2 row-sum norm",np.linalg.norm(B.sum(0)))
