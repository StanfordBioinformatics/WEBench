# WHY: Write the inferred one-to-one assignment as a uniquely maximised score matrix.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment = np.array([0, 5, 11, 6, 9, 3, 10, 8, 4, 1, 2, 7], dtype=int)
known = np.asarray(W["known_units"], dtype=int)
assert np.array_equal(np.sort(assignment), np.arange(12))
assert np.all(assignment[known >= 0] == known[known >= 0])

S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
rows, cols = linear_sum_assignment(-S)
assert np.array_equal(cols, assignment)

# Bound the best alternative by forbidding each selected edge in turn.
alternative_totals = []
for u, j in enumerate(assignment):
    T = S.copy()
    T[u,j] = -1000
    r,c = linear_sum_assignment(-T)
    alternative_totals.append(float(S[r,c].sum()))
assert max(alternative_totals) < 12.0

np.savez("/work/answer.npz", S=S)
print("Assignment:", assignment.tolist())
print("Winning score:", float(S[rows,cols].sum()))
print("Best alternative score:", max(alternative_totals))
print("Saved /work/answer.npz")
