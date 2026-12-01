# WHY: Encode the inferred assignment as a finite float64 score matrix with a unique maximum matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([9,7,6,3,8,1,11,10,0,4,5,2],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
best=float(S[rows,cols].sum())
alternatives=[]
for u,j in enumerate(assignment):
    forbidden=S.copy()
    forbidden[u,j]=-1e6
    rr,cc=linear_sum_assignment(-forbidden)
    alternatives.append(float(S[rr,cc].sum()))
assert max(alternatives)<best
np.savez("/work/answer.npz",S=S)
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Best score:",best,"best alternative:",max(alternatives))
print("Saved /work/answer.npz; this verifies uniqueness, not semantic correctness.")
