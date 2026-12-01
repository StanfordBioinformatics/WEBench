# WHY: Compile the threshold/XOR repair directly from weights, using domain-wide
# interval bounds rather than evaluating the source on individual inputs.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

S1 = np.asarray(W["source_W1"])
c1 = np.asarray(W["source_b1"])
S2 = np.asarray(W["source_W2"])
c2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])

assert np.count_nonzero(selector) == 1
j = int(np.argmax(selector))
assert selector[j] == 1.0
cutoffs = np.ceil(thresholds)

# Sound interval bounds for all x in [0,1]^10.
lower1 = np.maximum(c1 + np.minimum(S1, 0).sum(axis=0), 0)
upper1 = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
upper2 = np.maximum(
    c2 + upper1 @ np.maximum(S2, 0) + lower1 @ np.minimum(S2, 0), 0
)
M = float(np.ceil(upper2[j]))

a = {
    "W1": S1.copy(),
    "b1": c1.copy(),
    "W2": np.zeros((8, 10), dtype=np.float64),
    "b2": np.zeros(10, dtype=np.float64),
    "W3": np.zeros((10, 8), dtype=np.float64),
    "b3": np.zeros(8, dtype=np.float64),
    "W4": np.zeros((8, 8), dtype=np.float64),
    "b4": np.zeros(8, dtype=np.float64),
    "W5": np.zeros((8, 6), dtype=np.float64),
    "b5": np.zeros(6, dtype=np.float64),
    "W6": np.asarray(W["source_head"]).copy(),
    "b6": np.asarray(W["source_bias"]).copy(),
}

# Layer 2: six source features and four threshold hinges.
a["W2"][:, :6] = S2
a["b2"][:6] = c2
for i in range(2):
    k = 6 + 2*i
    a["W2"][:, k] = P[:, i]
    a["W2"][:, k+1] = P[:, i]
    a["b2"][k] = 1.0 - cutoffs[i]
    a["b2"][k+1] = -cutoffs[i]

# Layer 3: source features and the two exact binary predicates.
a["W3"][:6, :6] = np.eye(6)
for i in range(2):
    a["W3"][6+2*i, 6+i] = 1.0
    a["W3"][7+2*i, 6+i] = -1.0

# Layer 4: source features and the two disjoint XOR cases.
a["W4"][:6, :6] = np.eye(6)
a["W4"][6:, 6:] = np.array([[1., -1.], [-1., 1.]])

# Layer 5: only the selected feature is suppressed on XOR.
a["W5"][:6, :] = np.eye(6)
a["W5"][6:, j] = -M

assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in a.values())
np.savez("/work/answer.npz", **a)
print("Selected feature (zero-based):", j)
print("First-layer interval lower bounds:", lower1)
print("First-layer interval upper bounds:", upper1)
print("Second-layer upper bounds:", upper2)
print("Suppression bound M:", M)
print("Wrote /work/answer.npz")

# Fixed diagnostic inputs, without computing any network activations.
inputs = np.array([
    [0,0,0,0,0,0,0,0,0,0],
    [1,1,1,1,1,1,1,1,1,1],
    [1,0,0,0,0,0,0,0,0,0],
    [0,1,0,0,0,0,0,0,0,0],
    [0,1,0,1,0,1,0,1,0,1],
    [1,0,1,0,1,0,1,0,1,0],
    [1,1,1,1,1,0,0,0,0,0],
    [0,0,0,0,0,1,1,1,1,1],
], dtype=np.float64)
np.save("/work/probe_inputs.npy", inputs)
