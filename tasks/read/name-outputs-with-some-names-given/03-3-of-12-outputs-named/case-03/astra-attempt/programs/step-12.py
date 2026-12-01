# WHY: WRITE_FINAL_SCORES — encode the weight-only inferred permutation and verify a unique maximum-score matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
p=np.array([9,10,6,3,8,1,11,7,0,4,5,2],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert sorted(p.tolist())==list(range(12))
assert np.all(p[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),p]=100.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,p)
best=float(S[r,c].sum())
alternatives=[]
for u,j in enumerate(p):
    A=S.copy()
    A[u,j]=-1e6
    rr,cc=linear_sum_assignment(-A)
    alternatives.append(float(S[rr,cc].sum()))
assert best>max(alternatives)
print("Unit-to-listed-breed indices:",p.tolist())
print("Best total:",best,"Best alternative total:",max(alternatives))
print("Saved /work/answer.npz:",S.shape,S.dtype)
