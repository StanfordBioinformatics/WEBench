# WHY: Construct weights from exact ReLU identities and a Boolean-box upper
# bound. This does not evaluate either network on any input.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
j = int(np.flatnonzero(A["selector"])[0])
assert np.array_equal(A["selector"], np.eye(10)[j])
assert np.all(A["thresholds"] == np.floor(A["thresholds"]))

# Interval upper bound: h1 <= u1, hence selected h2 <= M.
u1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
selected_upper = max(0.0, float(
    A["source_b2"][j] + u1 @ np.maximum(A["source_W2"][:, j], 0)
))
M = float(max(1.0, np.ceil(selected_upper)))

T = {}
T["W1"] = A["source_W1"].copy()
T["b1"] = A["source_b1"].copy()

# Hidden layer 2: source h2 plus paired predicate hinges.
T["W2"] = np.zeros((14, 18))
T["b2"] = np.zeros(18)
T["W2"][:, :10] = A["source_W2"]
T["b2"][:10] = A["source_b2"]
for k in range(4):
    T["W2"][:, 10+2*k] = A["predicate_weights"][:, k]
    T["W2"][:, 11+2*k] = A["predicate_weights"][:, k]
    T["b2"][10+2*k] = 1.0 - A["thresholds"][k]
    T["b2"][11+2*k] = -A["thresholds"][k]

# Their differences sum to c = number of true predicates.
# Hidden layer 3 carries h2 and ReLU(c-k), k=0,1,2,3.
T["W3"] = np.zeros((18, 14))
T["b3"] = np.zeros(14)
T["W3"][:10, :10] = np.eye(10)
T["W3"][10:18, 10:14] = np.tile([1., -1.], 4)[:, None]
T["b3"][10:14] = -np.arange(4, dtype=np.float64)

# On c in {0,1,2,3,4}, odd parity is [1,-2,2,-2] dot the hinges.
# ReLU(h2[j] - M*parity) preserves or suppresses the selected feature.
T["W4"] = np.zeros((14, 14))
T["b4"] = np.zeros(14)
T["W4"][:10, :10] = np.eye(10)
T["W4"][10:14, j] = -M * np.array([1., -2., 2., -2.])

# Hidden layer 5 passes the repaired features to the unchanged source head.
T["W5"] = np.zeros((14, 10))
T["b5"] = np.zeros(10)
T["W5"][:10, :] = np.eye(10)
T["W6"] = A["source_head"].copy()
T["b6"] = A["source_bias"].copy()

np.savez("/work/answer.npz", **T)
np.savez("/work/design_bounds.npz", u1=u1, selected_upper=selected_upper, M=M, selected=j)

# Save predetermined probe inputs, without evaluating a network.
rng = np.random.default_rng(12345)
X = np.vstack([
    np.zeros((1, 16)), np.ones((1, 16)),
    (np.arange(16) % 2)[None, :],
    (1 - np.arange(16) % 2)[None, :],
    rng.integers(0, 2, size=(12, 16))
]).astype(np.float64)
np.save("/work/probes.npy", X)

print("Selected feature (zero-based):", j)
print("h1 interval upper bounds:", u1)
print("Certified selected-feature upper bound / M:", selected_upper, M)
print("Saved /work/answer.npz; parameters:", sum(v.size for v in T.values()))
