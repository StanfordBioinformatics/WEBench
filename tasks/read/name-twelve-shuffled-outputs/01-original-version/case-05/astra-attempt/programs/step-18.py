# WHY: Build the requested score matrix from weight-initialization alignment and verify its assignment margins.
import numpy as np
from scipy.optimize import linear_sum_assignment
R=np.load("/work/init_recovery.npz")
S=np.asarray(R["S"],dtype=np.float64)
u,j=linear_sum_assignment(-S)
names=["Abyssinian","American Pit Bull Terrier","Basset Hound","Beagle",
       "Bengal","Boxer","English Cocker Spaniel","German Shorthaired Pointer",
       "Leonberger","Maine Coon","Saint Bernard","Staffordshire Bull Terrier"]
best=float(S[u,j].sum())
alternatives=[]
for a,b in zip(u,j):
    T=S.copy();T[a,b]=-1000
    aa,bb=linear_sum_assignment(-T)
    alternatives.append(float(T[aa,bb].sum()))
print("Best matching total:",best)
print("Gap to best different matching:",best-max(alternatives))
print("Minimum rowwise correlation margin:",
      min(float(S[a,b]-np.max(np.delete(S[a],b))) for a,b in zip(u,j)))
b_actual=np.asarray(W["fc2_b"])[np.argsort(j)]
print("Independent head-bias correlation:",
      np.corrcoef(b_actual,R["init_fc2_b"])[0,1])
for a,b in zip(u,j):print(int(a),"->",int(b),names[b])
old=np.load("/work/weights.npz")
print("All supplied arrays unchanged:",
      all(np.array_equal(np.asarray(W[k]),old[k]) for k in W))
assert S.shape==(12,12) and S.dtype==np.float64 and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
