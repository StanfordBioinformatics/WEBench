# WHY: Construction block—derive global bounds and integer-score certificates,
# then write the exact five-hidden-layer repair without running any network.
import math
from pathlib import Path
import numpy as np

Path("/work").mkdir(exist_ok=True)
A = {k: np.asarray(v, dtype=np.float64) for k, v in W.items()}
selected = np.flatnonzero(A["selector"])
assert len(selected) == 1 and A["selector"][selected[0]] == 1
j = int(selected[0])

# Global interval bounds over the entire Boolean cube, not evaluations.
upper1 = np.maximum(
    A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0
)
upper2 = np.maximum(
    A["source_b2"] + upper1 @ np.maximum(A["source_W2"], 0), 0
)
M = float(math.ceil(float(upper2[j])) + 1)

# Certify that every predicate contribution lies on the integer lattice.
layer1_coeffs = np.vstack((A["source_W1"], A["source_b1"]))
scaled = 2 * layer1_coeffs
assert np.all(scaled == np.rint(scaled))
lattice = np.array([
    math.gcd(*(int(abs(v)) for v in scaled[:, k])) / 2
    for k in range(12)
])
contribution_lattices = lattice[:, None] * A["predicate_weights"]
assert np.all(contribution_lattices == np.rint(contribution_lattices))

T = {}
T["W1"] = A["source_W1"].copy()
T["b1"] = A["source_b1"].copy()

# Layer 2: eight original features and two hinges per predicate.
T["W2"] = np.zeros((12, 14), dtype=np.float64)
T["b2"] = np.zeros(14, dtype=np.float64)
T["W2"][:, :8] = A["source_W2"]
T["b2"][:8] = A["source_b2"]
thresholds = np.ceil(A["thresholds"])
for i in range(3):
    a, b = 8 + 2*i, 9 + 2*i
    T["W2"][:, a] = A["predicate_weights"][:, i]
    T["W2"][:, b] = A["predicate_weights"][:, i]
    T["b2"][a] = 1 - thresholds[i]
    T["b2"][b] = -thresholds[i]

# Layer 3: preserve features and produce the three exact Boolean bits.
T["W3"] = np.zeros((14, 11), dtype=np.float64)
T["b3"] = np.zeros(11, dtype=np.float64)
T["W3"][:8, :8] = np.eye(8)
for i in range(3):
    T["W3"][8 + 2*i, 8 + i] = 1
    T["W3"][9 + 2*i, 8 + i] = -1

# Layer 4: retain features and form ReLU(s), ReLU(s-1), ReLU(s-2).
T["W4"] = np.zeros((11, 11), dtype=np.float64)
T["b4"] = np.zeros(11, dtype=np.float64)
T["W4"][:8, :8] = np.eye(8)
T["W4"][8:, 8:] = 1
T["b4"][8:] = [0, -1, -2]

# Layer 5: parity = ReLU(s)-2*ReLU(s-1)+2*ReLU(s-2).
# Suppress only feature j when parity is one.
T["W5"] = np.zeros((11, 8), dtype=np.float64)
T["b5"] = np.zeros(8, dtype=np.float64)
T["W5"][:8, :] = np.eye(8)
T["W5"][8:, j] = [-M, 2*M, -2*M]

T["W6"] = A["source_head"].copy()
T["b6"] = A["source_bias"].copy()
assert sum(v.size for v in T.values()) == 797
np.savez("/work/answer.npz", **T)

# Fixed diagnostic inputs, for subsequent metered EXECUTE calls only.
rng = np.random.default_rng(202601)
inputs = np.vstack((
    np.zeros(16),
    np.ones(16),
    np.arange(16) % 2,
    1 - np.arange(16) % 2,
    rng.integers(0, 2, size=(12, 16)),
)).astype(np.float64)
np.save("/work/probe_inputs.npy", inputs)

print("Selected feature (zero-based):", j)
print("Global selected-feature upper bound:", upper2[j])
print("Suppression constant:", M)
print("Integer-score lattice certificate:", contribution_lattices.tolist())
print("Saved /work/answer.npz; 797 float64 parameters.")
