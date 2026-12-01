# WHY: Construct the repair analytically and bound the selected feature over the entire input box; no network is evaluated.
import numpy as np

S1 = np.asarray(W["source_W1"])
c1 = np.asarray(W["source_b1"])
S2 = np.asarray(W["source_W2"])
c2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])

assert np.count_nonzero(selector) == 1
selected = int(np.argmax(selector))
assert selector[selected] == 1
t = np.ceil(thresholds)

# Interval bounds over [0,1]^10, not activations at any particular input.
upper_h1 = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
upper_selected = max(0.0, float(c2[selected] +
                              upper_h1 @ np.maximum(S2[:, selected], 0)))
M = upper_selected + 1.0

A = {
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

# Layer 2: six original features and two ramp pairs.
A["W2"][:, :6] = S2
A["b2"][:6] = c2
for i in range(2):
    j = 6 + 2*i
    A["W2"][:, j:j+2] = P[:, i:i+1]
    A["b2"][j:j+2] = [1.0 - t[i], -t[i]]

# Layer 3: preserve six features and obtain two Boolean predicates.
A["W3"][:6, :6] = np.eye(6)
for i in range(2):
    A["W3"][6+2*i, 6+i] = 1.0
    A["W3"][7+2*i, 6+i] = -1.0

# Layer 4: preserve features and form the two mutually exclusive XOR terms.
A["W4"][:6, :6] = np.eye(6)
A["W4"][6:, 6:] = [[1.0, -1.0], [-1.0, 1.0]]

# Layer 5: suppress only the selected feature when XOR is true.
A["W5"][:6, :] = np.eye(6)
A["W5"][6:, selected] = -M

assert all(a.dtype == np.float64 for a in A.values())
np.savez("/work/answer.npz", **A)

# Fixed diagnostic inputs, generated without evaluating either network.
alternating = np.arange(10) % 2
half = np.array([1]*5 + [0]*5)
inputs = np.vstack([
    np.zeros(10), np.ones(10), np.eye(10),
    alternating, 1-alternating, half, 1-half
]).astype(np.float64)
np.save("/work/probe_inputs.npy", inputs)

print("Selected feature (zero-based):", selected)
print("Certified hidden1 upper bounds:", upper_h1)
print("Certified selected-feature upper bound:", upper_selected)
print("Suppression constant:", M)
print("Saved /work/answer.npz; parameter count:", sum(a.size for a in A.values()))
