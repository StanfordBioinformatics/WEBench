# WHY: Encode the selected weight-only inference and verify schema, anchors, uniqueness, and unchanged weights.
import numpy as np
from scipy.optimize import linear_sum_assignment
assignment=np.array([7,3,10,8,2,1,4,11,0,6,9,5],dtype=int)
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=float(S[r,c].sum())
alternatives=[]
for u,j in enumerate(assignment):
    cost=-S.copy()
    cost[u,j]=1e5
    rr,cc=linear_sum_assignment(cost)
    alternatives.append(float(S[rr,cc].sum()))
assert max(alternatives)<best
known=np.asarray(W["known_units"]).astype(int)
assert np.all(assignment[known>=0]==known[known>=0])
original=np.load("/work/weights.npz")
assert all(np.array_equal(W[k],original[k]) for k in W)
with np.load("/work/answer.npz") as f:
    assert f.files==["S"] and f["S"].shape==(12,12)
    assert f["S"].dtype==np.float64 and np.isfinite(f["S"]).all()
print("Unit-to-listed-breed:",assignment.tolist())
print("Best matching score:",best,"best alternative:",max(alternatives))
print("All supplied arrays unchanged. Saved /work/answer.npz.")
