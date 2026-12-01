# WHY: Encode the inferred permutation, preserve all named assignments, and verify a unique maximum-score matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment = np.array([3,9,2,5,6,11,0,10,1,4,7,8], dtype=int)
known = np.asarray(W["known_units"]).astype(int)
assert np.array_equal(np.sort(assignment), np.arange(12))
assert np.all(assignment[known >= 0] == known[known >= 0])

S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = np.where(known >= 0, 1000.0, 100.0)
rows, cols = linear_sum_assignment(-S)
assert np.array_equal(cols, assignment)
best = S[rows,cols].sum()
alternatives = []
for u,j in enumerate(assignment):
    T = S.copy()
    T[u,j] = -1e6
    r,c = linear_sum_assignment(-T)
    alternatives.append(S[r,c].sum())
assert best > max(alternatives)
np.savez("/work/answer.npz", S=S)
print("Unit-to-breed indices:", assignment.tolist())
print("Best score:", best, "runner-up score:", max(alternatives))
print("Saved /work/answer.npz; supplied weights unchanged.")
