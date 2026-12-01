# WHY: Write the selected weight-only assignment as a uniquely matched score matrix, without changing any supplied array.
import numpy as np
from scipy.optimize import linear_sum_assignment
snapshot=np.load("/work/weights.npz")
for k in W:
    assert np.array_equal(np.asarray(W[k]),snapshot[k]), k

assignment=np.array([1,8,6,7,11,4,0,10,5,3,2,9],dtype=int)
names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal","Birman",
       "Maine Coon","Miniature Pinscher","Newfoundland","Ragdoll",
       "Saint Bernard","Scottish Terrier","Siamese"]
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

rows,cols=linear_sum_assignment(S,maximize=True)
assert np.array_equal(cols,assignment)
best=S[rows,cols].sum()
second=-np.inf
for u in range(12):
    T=S.copy()
    T[u,assignment[u]]=-1e6
    r,c=linear_sum_assignment(T,maximize=True)
    second=max(second,S[r,c].sum())
assert best>second
assert np.isfinite(S).all() and np.abs(S).max()<=1e6
for u,j in enumerate(assignment):
    print(u,"->",j,names[j])
print("Selected matching score:",best,"best alternative:",second)
print("Supplied arrays unchanged; answer saved.")
