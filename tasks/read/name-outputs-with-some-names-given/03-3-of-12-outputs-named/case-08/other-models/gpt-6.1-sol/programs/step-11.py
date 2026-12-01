# WHY: Encode the weight-only inferred assignment and verify that its score matrix has a unique optimum.
import numpy as np
from scipy.optimize import linear_sum_assignment
mapping=np.array([0,1,7,6,9,3,4,2,10,8,11,5],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert sorted(mapping.tolist())==list(range(12))
assert np.all(mapping[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1000.
S[np.flatnonzero(known>=0),known[known>=0]]=10000.
r,c=linear_sum_assignment(S,maximize=True)
best=float(S[r,c].sum())
runner_up=-np.inf
for u,j in zip(r,c):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(T,maximize=True)
    runner_up=max(runner_up,float(T[rr,cc].sum()))
assert np.array_equal(c,mapping)
assert best>runner_up
assert np.all(np.isfinite(S)) and np.max(np.abs(S))<=1e6
np.savez("/work/answer.npz",S=S)
names=["Birman","British Shorthair","Egyptian Mau","German Shorthaired Pointer","Leonberger","Pomeranian",
       "Ragdoll","Russian Blue","Shiba Inu","Siamese","Staffordshire Bull Terrier","Wheaten Terrier"]
for u,j in enumerate(mapping):
    print(u,j,names[j])
print("Score:",best,"second-best:",runner_up,"unique-optimum margin:",best-runner_up)
print("Saved /work/answer.npz")
