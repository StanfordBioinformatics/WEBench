# WHY: Save a score matrix with a unique optimum at the inferred unit-to-breed assignment.
import numpy as np
assignment = np.array([7, 2, 4, 8, 9, 10, 6, 1, 5, 11, 3, 0], dtype=int)
known = np.asarray(W["known_units"], dtype=int)
assert np.array_equal(np.sort(assignment), np.arange(12))
assert np.all(assignment[known >= 0] == known[known >= 0])
S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = 1000.0
np.savez("/work/answer.npz", S=S)
print("Saved /work/answer.npz")
print("Unit-to-listed-breed assignment:", assignment.tolist())
print("Selected matching score: 12000; every different matching has strictly lower score.")
