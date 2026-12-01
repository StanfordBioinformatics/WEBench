# WHY: Construct the repair analytically and certify a global feature bound using interval arithmetic.
# No network is evaluated on any input.
import numpy as np
from pathlib import Path

A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
j = int(np.argmax(A["selector"]))
assert np.array_equal(A["selector"], np.eye(10)[j])
assert np.all(A["thresholds"] == np.ceil(A["thresholds"]))

# Bounds valid on the entire Boolean cube (indeed on [0,1]^16).
h1_upper = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
h2_upper = np.maximum(h1_upper @ np.maximum(A["source_W2"], 0) + A["source_b2"], 0)
M = float(2.0 ** np.ceil(np.log2(max(1.0, h2_upper[j] + 1.0))))

T = {}
T["W1"] = A["source_W1"].copy()
T["b1"] = A["source_b1"].copy()

# Layer 2: ten source features, then two hinges per predicate.
T["W2"] = np.zeros((14, 18), dtype=np.float64)
T["b2"] = np.zeros(18, dtype=np.float64)
T["W2"][:, :10] = A["source_W2"]
T["b2"][:10] = A["source_b2"]
for i in range(4):
    T["W2"][:, 10 + 2*i] = A["predicate_weights"][:, i]
    T["W2"][:, 11 + 2*i] = A["predicate_weights"][:, i]
    T["b2"][10 + 2*i] = 1.0 - A["thresholds"][i]
    T["b2"][11 + 2*i] = -A["thresholds"][i]

# Layer 3: preserve the features and form ReLU(n-k), k=0,1,2,3,
# where n is the number of true predicates.
T["W3"] = np.zeros((18, 14), dtype=np.float64)
T["b3"] = np.zeros(14, dtype=np.float64)
T["W3"][:10, :10] = np.eye(10)
for i in range(4):
    T["W3"][10 + 2*i, 10:14] = 1.0
    T["W3"][11 + 2*i, 10:14] = -1.0
T["b3"][10:14] = -np.arange(4, dtype=np.float64)

# Layer 4: parity is [1,-2,2,-2] dotted with the four hinges.
# ReLU(h2[j] - M*parity) is the desired conditional suppression.
T["W4"] = np.zeros((14, 14), dtype=np.float64)
T["b4"] = np.zeros(14, dtype=np.float64)
T["W4"][:10, :10] = np.eye(10)
T["W4"][10:14, j] = -M * np.array([1.0, -2.0, 2.0, -2.0])

# Layer 5: identity transport of the ten repaired nonnegative features.
T["W5"] = np.zeros((14, 10), dtype=np.float64)
T["b5"] = np.zeros(10, dtype=np.float64)
T["W5"][:10, :] = np.eye(10)
T["W6"] = A["source_head"].copy()
T["b6"] = A["source_bias"].copy()

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **T)
np.savez("/work/repair_certificate.npz", selected_index=j,
         h1_upper=h1_upper, h2_upper=h2_upper, gate_M=M)

print("Selected feature (zero-based):", j)
print("First-layer interval upper bounds:", h1_upper)
print("Selected-feature interval upper bound:", h2_upper[j])
print("Suppression constant:", M)
print("Parameter count:", sum(a.size for a in T.values()))
print("All parameters are half-integer multiples:", all(np.all(2*a == np.round(2*a)) for a in T.values()))
print("Wrote /work/answer.npz")
