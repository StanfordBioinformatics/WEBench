# WHY: Independently verify the row alignment on disjoint weight subsets and save the required float64 score matrix.
import numpy as np
from scipy.optimize import linear_sum_assignment
r=np.load("/work/recovered_initialization.npz")
A=W["fc2_w"]
B=r["fc2_w"]
S=np.asarray(r["S"],dtype=np.float64)
u,j=linear_sum_assignment(-S)
for label,idx in [("even columns",np.arange(0,128,2)),("odd columns",np.arange(1,128,2))]:
    a=A[:,idx]; b=B[:,idx]
    s=a@b.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    _,p=linear_sum_assignment(-s)
    print(label,"assignment",p,"agrees",np.array_equal(p,j))
    assert np.array_equal(p,j)
best=float(S[u,j].sum())
alternatives=[]
for row,col in zip(u,j):
    s=S.copy()
    s[row,col]=-1e6
    uu,jj=linear_sum_assignment(-s)
    alternatives.append(float(S[uu,jj].sum()))
print("best total",best,"margin over next assignment",best-max(alternatives))
names=["American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle","Boxer","English Cocker Spaniel","English Setter","Havanese","Miniature Pinscher","Newfoundland","Saint Bernard","Scottish Terrier"]
for row,col in zip(u,j):
    print(f"unit {row}: {names[col]}")
old=np.load("/work/weights.npz")
assert all(np.array_equal(W[k],old[k]) for k in W)
assert S.shape==(12,12) and S.dtype==np.float64 and np.isfinite(S).all()
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz; all supplied arrays unchanged.")
