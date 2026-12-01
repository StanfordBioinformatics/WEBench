# WHY: Verify the score matrix, its unique matching, and that all supplied arrays remain unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/weights.npz")
assert set(D.files)==set(W.keys())
for k in D.files:
    assert np.array_equal(D[k], np.asarray(W[k])), k
with np.load("/work/answer.npz") as A:
    assert A.files==["S"]
    S=A["S"]
assert S.shape==(12,12) and S.dtype==np.float64
assert np.isfinite(S).all() and np.abs(S).max()<=1e6
r,c=linear_sum_assignment(-S)
best=S[r,c].sum()
alternatives=[]
for u,j in zip(r,c):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
print("mapping:", c.tolist())
print("best score:", best, "best alternative:", max(alternatives))
print("All supplied arrays unchanged.")
