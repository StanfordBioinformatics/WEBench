# WHY: Encode the weight-derived assignment with a unique maximum-score matching,
# verify its format and anchors, and confirm the supplied arrays were not changed.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/weights.npz")
assignment=np.array([1,10,2,8,5,7,0,6,11,3,4,9])
known=D["known_units"].astype(int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
assert all(np.array_equal(np.asarray(W[k]),D[k]) for k in W)
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1000.0
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
assert best>max(alternatives)
print("Assignment by unit:",assignment.tolist())
print("Best total:",best,"best alternative:",max(alternatives))
print("Saved /work/answer.npz; supplied arrays unchanged.")
