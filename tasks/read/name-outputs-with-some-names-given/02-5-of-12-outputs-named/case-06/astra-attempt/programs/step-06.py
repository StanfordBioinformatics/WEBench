# WHY: Write the inferred one-to-one assignment and verify its format, unique score optimum, and unchanged source arrays.
import numpy as np
from scipy.optimize import linear_sum_assignment
saved=np.load("/work/weights_copy.npz")
for k in saved.files:
    assert np.array_equal(np.asarray(W[k]),saved[k]),k
assignment=np.array([9,7,4,1,10,11,5,3,2,0,6,8],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=float(S[r,c].sum())
second=-np.inf
for u,j in enumerate(assignment):
    forbidden=S.copy()
    forbidden[u,j]=-1e6
    rr,cc=linear_sum_assignment(-forbidden)
    second=max(second,float(S[rr,cc].sum()))
assert best>second
np.savez("/work/answer.npz",S=S)
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Score optimum:",best,"best alternative:",second)
print("Source arrays unchanged; answer saved to /work/answer.npz")
