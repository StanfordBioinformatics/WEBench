# WHY: Encode the weight-only inferred bijection as a score matrix with a unique maximum matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
breeds = [
    "Basset Hound", "Birman", "Boxer", "English Cocker Spaniel",
    "Great Pyrenees", "Pomeranian", "Pug", "Ragdoll",
    "Samoyed", "Shiba Inu", "Siamese", "Wheaten Terrier"
]
assignment = np.array([9, 8, 11, 4, 5, 3, 0, 2, 10, 7, 1, 6])
assert np.array_equal(np.sort(assignment), np.arange(12))
assert np.all(np.asarray(W["known_units"]) == -1)
S = np.zeros((12, 12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
np.savez("/work/answer.npz", S=S)
r, c = linear_sum_assignment(-S)
assert np.array_equal(c, assignment)
# Forbid each selected edge in turn to establish uniqueness of this matrix's optimum.
alternatives = []
for u, j in enumerate(assignment):
    T = S.copy()
    T[u, j] = -100.0
    rr, cc = linear_sum_assignment(-T)
    alternatives.append(float(T[rr, cc].sum()))
print("Chosen matching score:", float(S[r,c].sum()))
print("Best alternative score:", max(alternatives))
for u, j in enumerate(assignment):
    print(f"{u}: {breeds[j]}")
print("Saved /work/answer.npz")
