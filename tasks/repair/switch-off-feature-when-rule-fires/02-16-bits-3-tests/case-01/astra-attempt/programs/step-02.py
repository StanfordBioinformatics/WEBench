# WHY: Construct the repair analytically and bound the suppression constant
# over the entire Boolean cube, without evaluating any network.
import numpy as np

A = {name: np.asarray(value, dtype=np.float64) for name, value in W.items()}
selector = A["selector"]
assert np.count_nonzero(selector) == 1
j = int(np.argmax(selector))
assert selector[j] == 1.0

# Interval bounds: x lies in [0,1]^16, and ReLU outputs are nonnegative.
u1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
u2 = np.maximum(A["source_b2"] + u1 @ np.maximum(A["source_W2"], 0), 0)
M = float(2 ** int(np.ceil(np.log2(max(1.0, float(u2[j]) + 1.0)))))
assert M > u2[j]

T = {
    "W1": A["source_W1"].copy(),
    "b1": A["source_b1"].copy(),
    "W2": np.zeros((12, 14), dtype=np.float64),
    "b2": np.zeros(14, dtype=np.float64),
    "W3": np.zeros((14, 11), dtype=np.float64),
    "b3": np.zeros(11, dtype=np.float64),
    "W4": np.zeros((11, 11), dtype=np.float64),
    "b4": np.zeros(11, dtype=np.float64),
    "W5": np.zeros((11, 8), dtype=np.float64),
    "b5": np.zeros(8, dtype=np.float64),
    "W6": A["source_head"].copy(),
    "b6": A["source_bias"].copy(),
}

# Layer 2: eight source h2 features and two ramps per predicate.
T["W2"][:, :8] = A["source_W2"]
T["b2"][:8] = A["source_b2"]
cutoffs = np.ceil(A["thresholds"])
for i in range(3):
    a, b = 8 + 2*i, 9 + 2*i
    T["W2"][:, a] = A["predicate_weights"][:, i]
    T["W2"][:, b] = A["predicate_weights"][:, i]
    T["b2"][a] = 1.0 - cutoffs[i]
    T["b2"][b] = -cutoffs[i]

# Layer 3: eight source features and three exact predicate bits.
T["W3"][:8, :8] = np.eye(8)
for i in range(3):
    T["W3"][8 + 2*i, 8 + i] = 1.0
    T["W3"][9 + 2*i, 8 + i] = -1.0

# Layer 4: eight source features and k, ReLU(k-1), ReLU(k-2).
T["W4"][:8, :8] = np.eye(8)
T["W4"][8:11, 8:11] = 1.0
T["b4"][8:11] = [0.0, -1.0, -2.0]

# Layer 5: preserve seven features; suppress the selected one iff parity is odd.
T["W5"][:8, :] = np.eye(8)
T["W5"][8:11, j] = [-M, 2*M, -2*M]

expected_shapes = {
    "W1": (16,12), "b1": (12,), "W2": (12,14), "b2": (14,),
    "W3": (14,11), "b3": (11,), "W4": (11,11), "b4": (11,),
    "W5": (11,8), "b5": (8,), "W6": (8,2), "b6": (2,)
}
assert set(T) == set(expected_shapes)
for name, shape in expected_shapes.items():
    assert T[name].shape == shape
    assert T[name].dtype == np.float64
    assert np.isfinite(T[name]).all()

np.savez("/work/answer.npz", **T)
print("Selected feature (zero-based):", j)
print("First-layer interval upper bounds:", u1)
print("Second-layer interval upper bounds:", u2)
print("Suppression constant:", M)
print("Parameters:", sum(a.size for a in T.values()))
print("Saved /work/answer.npz")
