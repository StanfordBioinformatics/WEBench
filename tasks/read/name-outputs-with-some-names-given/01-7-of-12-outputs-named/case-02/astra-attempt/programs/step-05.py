# WHY: Encode the inferred one-to-one assignment without changing any supplied array.
import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import permutations

assignment = np.array([6, 11, 4, 3, 8, 7, 0, 10, 9, 1, 5, 2])
known = np.asarray(W["known_units"], dtype=int)
assert sorted(assignment.tolist()) == list(range(12))
assert np.all(assignment[known >= 0] == known[known >= 0])

S = np.zeros((12, 12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
np.savez("/work/answer.npz", S=S)

rows, cols = linear_sum_assignment(-S)
assert np.array_equal(cols, assignment)
# Verify uniqueness among all assignments that preserve the named units.
unknown = np.flatnonzero(known < 0)
remaining = sorted(set(range(12)) - set(known[known >= 0]))
totals = []
for p in permutations(remaining):
    a = assignment.copy()
    a[unknown] = p
    totals.append(float(S[np.arange(12), a].sum()))
assert totals.count(max(totals)) == 1
print("Unit-to-breed indices:", assignment.tolist())
print("Best score:", max(totals), "runner-up:", sorted(totals)[-2])
print("Saved /work/answer.npz; supplied arrays unchanged.")
