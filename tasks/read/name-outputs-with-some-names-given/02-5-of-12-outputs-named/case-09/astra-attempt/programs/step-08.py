# WHY: Encode the selected weight-only reading as a finite float64 score
# matrix and verify that it has a unique maximum-score assignment.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([2,3,9,6,7,5,4,1,0,8,11,10],dtype=int)
known=np.asarray(W["known_units"]).astype(int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
best=float(S[r,c].sum())
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(float(S[rr,cc].sum()))
print("Assignment:",c.tolist())
print("Best score:",best)
print("Best distinct assignment score:",max(alternatives))
print("Unique-assignment margin:",best-max(alternatives))
print("Saved /work/answer.npz:",S.shape,S.dtype)
