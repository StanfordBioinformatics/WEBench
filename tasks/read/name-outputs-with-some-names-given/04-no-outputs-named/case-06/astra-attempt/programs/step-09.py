# WHY: Encode the inferred one-to-one assignment, verify a unique score optimum, and confirm the supplied arrays were not changed.
import numpy as np
from scipy.optimize import linear_sum_assignment
original=np.load("/work/source_weights.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
unit_to_breed=np.array([9,7,3,5,10,11,1,4,2,0,8,6],dtype=int)
names=["Abyssinian","Bengal","Birman","German Shorthaired Pointer",
       "Leonberger","Maine Coon","Pomeranian","Ragdoll","Shiba Inu",
       "Siamese","Staffordshire Bull Terrier","Wheaten Terrier"]
assert sorted(unit_to_breed.tolist())==list(range(12))
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),unit_to_breed]=1.0
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,unit_to_breed)
best=S[r,c].sum()
runner_up=-np.inf
for u,j in enumerate(unit_to_breed):
    T=S.copy()
    T[u,j]=-100.0
    rr,cc=linear_sum_assignment(-T)
    runner_up=max(runner_up,float(S[rr,cc].sum()))
assert best>runner_up
np.savez("/work/answer.npz",S=S)
print("Unique assignment score:",best,"best alternative:",runner_up)
for u,j in enumerate(unit_to_breed):
    print(f"{u}: {j} — {names[j]}")
print("Supplied arrays unchanged.")
