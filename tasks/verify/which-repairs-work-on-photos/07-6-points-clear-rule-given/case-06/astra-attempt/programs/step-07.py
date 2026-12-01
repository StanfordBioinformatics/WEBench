# WHY: Apply the supplied median-gap rule to weight-edit magnitudes and save the verdict vector.
import numpy as np
Z = np.load("/work/weight_comparisons.npz")
D1, D2 = Z["D1"], Z["D2"]

# Frobenius norm of the constant-row component, output-weight change,
# and Euclidean norms of the two bias changes.
features = np.column_stack([
    np.sqrt(128) * np.linalg.norm(D1[:, :, :128].mean(axis=2), axis=1),
    np.linalg.norm(D2[:, :, :128], axis=(1, 2)),
    np.linalg.norm(D1[:, :, 128], axis=1),
    np.linalg.norm(D2[:, :, 128], axis=1),
])
median = np.median(features, axis=0)
scores = np.linalg.norm(features - median, axis=1)
order = np.argsort(scores)
gaps = np.diff(scores[order])
k = int(3 + np.argmax(gaps[2:7]))

accept = np.zeros(10, dtype=np.float64)
accept[order[:k]] = 1.0
np.savez("/work/answer.npz", accept=accept)
print("Median-gap scoring:")
print("Scores:", scores)
print("Order:", order)
print("Permitted gaps (after 3 through 7 candidates):", gaps[2:7])
print("Selected count:", k)
print("accept:", accept)
