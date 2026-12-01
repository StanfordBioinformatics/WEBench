# WHY: Encode the weight-only inferred assignment as the required finite float64 score matrix.
import numpy as np
from scipy.optimize import linear_sum_assignment

breeds = [
    "American Bulldog", "Birman", "English Setter",
    "German Shorthaired Pointer", "Great Pyrenees", "Havanese",
    "Leonberger", "Pug", "Ragdoll", "Samoyed", "Siamese",
    "Staffordshire Bull Terrier"
]
assignment = np.array([2, 7, 10, 3, 11, 0, 1, 9, 4, 5, 8, 6])
S = np.zeros((12, 12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
np.savez("/work/answer.npz", S=S)

rows, cols = linear_sum_assignment(-S)
assert np.array_equal(cols, assignment)
assert np.isfinite(S).all()
for u, j in enumerate(assignment):
    print(u, breeds[j])
print("Saved /work/answer.npz:", S.shape, S.dtype)
