# WHY: Detect row reassignment and related repair strengths using only head-weight comparisons.
import numpy as np
from scipy.optimize import linear_sum_assignment

Z = np.load("/work/head_analysis.npz")
A1, A2, D1, D2, H1, H2 = [Z[k] for k in ("A1", "A2", "D1", "D2", "H1", "H2")]

def cosine_matrix(X, Y):
    return (X @ Y.T) / np.maximum(
        np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(Y, axis=1)[None, :], 1e-15)

for label, A, H in (("fc1", A1, H1), ("fc2", A2, H2)):
    ref = A[:, :-1].copy()
    ref -= ref.mean(axis=1, keepdims=True)
    med = np.median(H[:, :, :-1], axis=0)
    med -= med.mean(axis=1, keepdims=True)
    print("\nCentered-row identity checks:", label)
    for j in range(10):
        X = H[j, :, :-1].copy()
        X -= X.mean(axis=1, keepdims=True)
        details = []
        for reference in (ref, med):
            C = cosine_matrix(X, reference)
            rows, cols = linear_sum_assignment(-C)
            changed = [(int(r), int(c)) for r, c in zip(rows, cols) if r != c]
            nearest = np.argmax(C, axis=1)
            nonself = np.flatnonzero(nearest != np.arange(len(nearest)))
            details.append({
                "assignment_changes": changed,
                "nearest_changes": [(int(r), int(nearest[r])) for r in nonself],
                "min_self_cosine": round(float(np.diag(C).min()), 4),
                "mean_self_cosine": round(float(np.diag(C).mean()), 4)
            })
        print(j, "vs source:", details[0], "vs median:", details[1])

print("\nPairwise cosine similarities of fc1 edits:")
F = D1.reshape(10, -1)
print(np.round(cosine_matrix(F, F), 3))
print("\nPairwise cosine similarities of fc1 row-mean steps:")
M = D1[:, :, :-1].mean(axis=2)
print(np.round(cosine_matrix(M, M), 3))
print("\nPairwise cosine similarities of fc2 weight edits:")
F = D2[:, :, :-1].reshape(10, -1)
print(np.round(cosine_matrix(F, F), 3))
