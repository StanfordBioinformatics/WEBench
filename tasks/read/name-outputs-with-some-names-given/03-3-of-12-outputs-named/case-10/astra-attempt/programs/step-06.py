# WHY: Encode the inferred bijection as a finite float64 score matrix with a
# unique maximum-score matching, while preserving all supplied arrays.
import numpy as np
from scipy.optimize import linear_sum_assignment
breed_for_unit=np.array([1,8,6,7,11,4,0,10,5,3,2,9],dtype=int)
known=np.asarray(W["known_units"]).astype(int)
assert sorted(breed_for_unit.tolist())==list(range(12))
assert np.all(breed_for_unit[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),breed_for_unit]=1.0
np.savez("/work/answer.npz",S=S)
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,breed_for_unit)
# Forbid each selected edge to verify no alternative matching ties.
best=S[rows,cols].sum()
second=-np.inf
for u,j in enumerate(breed_for_unit):
    T=S.copy()
    T[u,j]=-1e6
    r,c=linear_sum_assignment(-T)
    second=max(second,S[r,c].sum())
print("Unit-to-listed-breed indices:",breed_for_unit.tolist())
print("Chosen score:",best,"Best alternative score:",second)
print("Saved /work/answer.npz",S.shape,S.dtype)
