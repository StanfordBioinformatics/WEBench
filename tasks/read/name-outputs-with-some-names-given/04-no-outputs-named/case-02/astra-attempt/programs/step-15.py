# WHY: Write the inferred one-to-one assignment and verify that its score
# matrix has a unique optimum. This checks construction, not breed correctness.
import numpy as np
from scipy.optimize import linear_sum_assignment

# Listed-breed index for output units 0 through 11.
assignment = np.array([7, 1, 4, 3, 2, 5, 11, 10, 8, 6, 9, 0])
names = [
    "American Bulldog", "Basset Hound", "Boxer", "British Shorthair",
    "Egyptian Mau", "English Cocker Spaniel", "English Setter",
    "German Shorthaired Pointer", "Havanese", "Leonberger",
    "Russian Blue", "Staffordshire Bull Terrier"
]
assert np.array_equal(np.sort(assignment), np.arange(12))
S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
rows, cols = linear_sum_assignment(-S)
best = S[rows, cols].sum()
assert np.array_equal(cols, assignment)
# Any distinct assignment omits at least one selected edge.
for u, j in enumerate(assignment):
    alternative = S.copy()
    alternative[u,j] = -100.0
    r, c = linear_sum_assignment(-alternative)
    assert alternative[r,c].sum() < best
assert np.isfinite(S).all() and np.max(np.abs(S)) <= 1e6
np.savez("/work/answer.npz", S=S)
for u,j in enumerate(assignment):
    print(f"{u}: {names[j]}")
print("Saved /work/answer.npz; unique constructed matching score:", best)
