# WHY: Inspect coupling between supplied weight edits and retained-label contrasts, using matrix products only.
import numpy as np
d=np.load("/work/heads.npz")
c=np.load("/work/components.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
P=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j in [0,2,3,5,6,7,8,9]:
    E=D1[j]
    # Summaries of coefficient matrices, not outputs at an input.
    linear1=P@B[:,:-1]@E[:,:-1]
    linear2=P@D2[j,:,:-1]@A[:,:-1]
    quad=P@D2[j,:,:-1]@E[:,:-1]
    print("CAND",j)
    print(" column-mean first-layer contribution",linear1.mean(axis=1))
    print(" column-mean last-layer contribution",linear2.mean(axis=1))
    print(" column-mean bilinear contribution",quad.mean(axis=1))
    print(" first-layer edit row-mean quantiles",np.quantile(E[:,:-1].mean(axis=1),[0,.25,.5,.75,1]))

# Baseline sparse-bias-free repairs for bookkeeping.
R2=D2[2].copy()
R2[[2,6,10],-1]+=0.675
R9=D2[9].copy()
R9[[0,2,3,9],-1]+=0.975
print("Baseline C2 biases",(B+R2)[:,-1])
print("Baseline C9 biases",(B+R9)[:,-1])
print("Baseline C2 output contrasts Frobenius",np.linalg.norm(P@(B+R2)))
print("Baseline C9 output contrasts Frobenius",np.linalg.norm(P@(B+R9)))
print("Sparse bias damage contrast norms",
      np.linalg.norm(P@(D2[2]-R2)),np.linalg.norm(P@(D2[9]-R9)))
