# WHY: Encode the weight-derived proposed assignment as a score matrix with
# a unique maximum-total matching. Do not modify any supplied array.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([1,8,11,3,7,5,10,2,0,4,9,6],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
best=S[r,c].sum()
alternatives=[]
for u,j in zip(r,c):
    T=S.copy()
    T[u,j]=-1000.0
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
print("Assignment:",c.tolist())
print("Best total:",best)
print("Best competing total:",max(alternatives))
print("Unique matching margin:",best-max(alternatives))
print("Saved /work/answer.npz; shape",S.shape,"dtype",S.dtype)
