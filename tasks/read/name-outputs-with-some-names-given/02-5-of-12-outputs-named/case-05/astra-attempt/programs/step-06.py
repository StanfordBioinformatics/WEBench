# WHY: Save the weight-derived assignment and verify that its score matrix has a unique maximum-total matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([3,10,2,8,5,7,0,6,11,1,4,9],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
best=float(S[r,c].sum())
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1000.0
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(float(S[rr,cc].sum()))
assert best==12.0 and max(alternatives)<best
print("Unit-to-listed-breed assignment:",assignment.tolist())
print("Best score:",best,"best different matching:",max(alternatives))
print("Saved /work/answer.npz; keys:",np.load("/work/answer.npz").files)
