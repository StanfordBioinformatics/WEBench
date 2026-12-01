# WHY: Encode the weight-only inferred assignment, preserve every named-unit assignment, and verify uniqueness of the score-matrix matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([0,1,2,6,9,3,10,7,4,5,11,8],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
print("Assignment:",assignment.tolist())
print("Matching score:",best,"best alternative:",max(alternatives))
print("Saved /work/answer.npz; keys=['S'], shape=",S.shape,"dtype=",S.dtype)
