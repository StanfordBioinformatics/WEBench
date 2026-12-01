# WHY: Encode the weight-analysis-based assignment as a score matrix and
# verify that its maximum-score matching is unique, without testing behavior.
import numpy as np
from scipy.optimize import linear_sum_assignment

names = [
    "Abyssinian", "American Pit Bull Terrier", "Beagle", "Bengal",
    "Birman", "German Shorthaired Pointer", "Leonberger", "Maine Coon",
    "Ragdoll", "Saint Bernard", "Siamese", "Staffordshire Bull Terrier"
]
assignment = np.array([7,9,2,11,6,1,0,10,5,4,3,8])
S = np.zeros((12,12), dtype=np.float64)
S[np.arange(12), assignment] = 1.0
np.savez("/work/answer.npz", S=S)

r,c = linear_sum_assignment(-S)
best = float(S[r,c].sum())
alternatives = []
for u,j in zip(r,c):
    modified = S.copy()
    modified[u,j] = -1e6
    rr,cc = linear_sum_assignment(-modified)
    alternatives.append(float(S[rr,cc].sum()))
assert np.array_equal(c, assignment)
assert max(alternatives) < best
assert S.dtype == np.float64 and np.isfinite(S).all()
print("Best score:", best, "best alternative score:", max(alternatives))
for u,j in enumerate(assignment):
    print(f"{u}: {names[j]}")
