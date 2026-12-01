# WHY: Encode the weight-only inferred assignment with a unique optimal matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([0,5,11,6,9,3,10,8,4,1,2,7],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=float(S[r,c].sum())
# Every alternative omits at least one selected edge. Check each such exclusion.
alternative_scores=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternative_scores.append(float(S[rr,cc].sum()))
print("Assignment:",assignment.tolist())
print("Optimal score:",best)
print("Best alternative score:",max(alternative_scores))
print("Unique-matching gap:",best-max(alternative_scores))
print("Saved S:",S.shape,S.dtype,"finite:",np.isfinite(S).all())
original=np.load("/work/weights_copy.npz")
print("All supplied arrays unchanged:",
      all(np.array_equal(np.asarray(W[k]),original[k]) for k in W))
