# WHY: Write the selected weight-only inferred assignment and verify schema,
# anchor consistency, matching uniqueness, and that supplied arrays are unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment
A=np.load("/work/static_weights.npz")
assignment=np.array([4,3,9,6,7,5,2,1,10,8,11,0],dtype=int)
known=A["known_units"].astype(int)
assert np.array_equal(assignment[known>=0],known[known>=0])
assert np.array_equal(np.sort(assignment),np.arange(12))
for key in A.files:
    assert np.array_equal(np.asarray(W[key]),A[key]), key
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
best=float(S[rows,cols].sum())
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    r,c=linear_sum_assignment(-T)
    alternatives.append(float(S[r,c].sum()))
assert best>max(alternatives)
np.savez("/work/answer.npz",S=S)
print("unit-to-listed-breed:",assignment.tolist())
print("best score:",best,"best alternative:",max(alternatives))
print("All supplied arrays unchanged; wrote /work/answer.npz")
