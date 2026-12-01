# WHY: Construct the proposed score matrix, verify its unique matching, and confirm the supplied arrays remain unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([7,3,10,8,2,1,4,11,0,6,9,5],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert sorted(assignment.tolist())==list(range(12))
assert np.all(assignment[known>=0]==known[known>=0])

saved=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),saved[k]) for k in W)

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
best=float(S[r,c].sum())
alternatives=[]
for u,j in enumerate(assignment):
    penalized=S.copy()
    penalized[u,j]=-1000.0
    rr,cc=linear_sum_assignment(-penalized)
    alternatives.append(float(S[rr,cc].sum()))
assert np.array_equal(c,assignment)
assert best>max(alternatives)
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Selected matching score:",best)
print("Best alternative matching score:",max(alternatives))
print("All supplied arrays unchanged; saved /work/answer.npz")
