# WHY: Encode the inferred assignment and all seven supplied anchors as a
# score matrix with a unique maximum-total one-to-one matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment = np.array([1,8,6,10,11,4,0,7,5,3,2,9], dtype=int)
known = np.asarray(W["known_units"]).astype(int)
assert np.array_equal(np.sort(assignment), np.arange(12))
assert np.all(assignment[known >= 0] == known[known >= 0])

S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
r,c = linear_sum_assignment(-S)
assert np.array_equal(c, assignment)
best = S[r,c].sum()
alternatives = []
for u,j in enumerate(assignment):
    T = S.copy()
    T[u,j] = -100.0
    rr,cc = linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
assert max(alternatives) < best

np.savez("/work/answer.npz", S=S)
print("Unit-to-listed-breed indices:", assignment.tolist())
print("Selected total:", best, "best alternative total:", max(alternatives))
print("Saved /work/answer.npz")
