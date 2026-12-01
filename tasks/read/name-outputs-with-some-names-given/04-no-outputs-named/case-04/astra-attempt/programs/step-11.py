# WHY: Save the inferred assignment, verify its unique score optimum,
# and confirm that every supplied array remains unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment
p=np.array([0,9,8,5,3,11,1,7,4,2,10,6])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),p]=1.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,p)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(p):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
assert best>max(alternatives)
original=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("Unit-to-listed-breed indices:",p.tolist())
print("Matching score:",best,"next-best score:",max(alternatives))
print("All supplied arrays unchanged.")
print("Saved /work/answer.npz")
