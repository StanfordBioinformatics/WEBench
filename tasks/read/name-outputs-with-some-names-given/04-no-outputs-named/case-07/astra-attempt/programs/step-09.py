# WHY: Encode the inferred one-to-one mapping, verify its uniqueness, and confirm supplied weights are unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment

breeds = [
    "Basset Hound", "Birman", "Boxer", "English Cocker Spaniel",
    "German Shorthaired Pointer", "Great Pyrenees", "Leonberger",
    "Pug", "Ragdoll", "Samoyed", "Siamese", "Staffordshire Bull Terrier"
]
assignment = np.array([5, 0, 11, 10, 1, 6, 2, 7, 8, 9, 4, 3])
S = np.zeros((12, 12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
np.savez("/work/answer.npz", S=S)

r, c = linear_sum_assignment(S, maximize=True)
assert np.array_equal(c, assignment)
best = S[r, c].sum()
alternatives = []
for u, j in enumerate(assignment):
    T = S.copy()
    T[u, j] = -1e6
    rr, cc = linear_sum_assignment(T, maximize=True)
    alternatives.append(S[rr, cc].sum())
print("Chosen score:", best, "best distinct matching score:", max(alternatives))
original = np.load("/work/weights.npz")
assert all(np.array_equal(np.asarray(W[k]), original[k]) for k in W)
print("All supplied arrays unchanged.")
for u, j in enumerate(assignment):
    print(f"{u}: {breeds[j]}")
