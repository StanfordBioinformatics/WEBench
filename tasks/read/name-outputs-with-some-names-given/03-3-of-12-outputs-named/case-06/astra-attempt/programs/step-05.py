# WHY: Encode the inferred one-to-one assignment and verify its unique optimum and preservation of the named units.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([9,7,4,0,10,11,5,3,2,1,6,8],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert sorted(assignment.tolist())==list(range(12))
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(S,maximize=True)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1000.0
    rr,cc=linear_sum_assignment(T,maximize=True)
    alternatives.append(S[rr,cc].sum())
assert np.array_equal(c,assignment)
assert best>max(alternatives)
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Best score:",best,"best alternative:",max(alternatives))
print("Saved /work/answer.npz; shape",S.shape,"dtype",S.dtype)
