# WHY: Construct the repair algebraically; interval bounds guarantee exact suppression.
import numpy as np

A = {k: np.array(W[k], dtype=np.float64, copy=True) for k in (
    "source_W1", "source_b1", "source_W2", "source_b2",
    "source_head", "source_bias", "predicate_weights", "thresholds", "selector"
)}
s = int(np.argmax(A["selector"]))
assert np.array_equal(A["selector"], np.eye(6)[s])

# Interval upper bounds over the entire continuous cube [0,1]^10.
u1 = np.maximum(0.0, A["source_b1"] +
                np.maximum(A["source_W1"], 0.0).sum(axis=0))
u2 = np.maximum(0.0, A["source_b2"] +
                u1 @ np.maximum(A["source_W2"], 0.0))
M = float(u2[s])

T = {
    "W1": A["source_W1"], "b1": A["source_b1"],
    "W2": np.zeros((8, 10)), "b2": np.zeros(10),
    "W3": np.zeros((10, 8)), "b3": np.zeros(8),
    "W4": np.zeros((8, 8)), "b4": np.zeros(8),
    "W5": np.zeros((8, 6)), "b5": np.zeros(6),
    "W6": A["source_head"], "b6": A["source_bias"],
}

# Layer 2: six source features and two ramps per predicate.
T["W2"][:, :6] = A["source_W2"]
T["b2"][:6] = A["source_b2"]
for i in range(2):
    c = 6 + 2*i
    T["W2"][:, c:c+2] = A["predicate_weights"][:, i:i+1]
    T["b2"][c:c+2] = [1 - A["thresholds"][i], -A["thresholds"][i]]

# Layer 3: ramp differences are exactly the predicate bits on integer scores.
T["W3"][:6, :6] = np.eye(6)
T["W3"][6, 6], T["W3"][7, 6] = 1, -1
T["W3"][8, 7], T["W3"][9, 7] = 1, -1

# Layer 4: the two mutually exclusive XOR branches.
T["W4"][:6, :6] = np.eye(6)
T["W4"][6:, 6:] = [[1, -1], [-1, 1]]

# Layer 5: preserve other features; suppress the selected one under XOR.
T["W5"][:6, :] = np.eye(6)
T["W5"][6:, s] = -M

np.savez("/work/answer.npz", **T)
np.savez("/work/construction_bounds.npz", hidden1_upper=u1,
         hidden2_upper=u2, selected=np.array(s), suppression_bound=np.array(M))

# Fixed diagnostic inputs, not used to choose any weights.
X = np.vstack([
    np.zeros(10), np.ones(10), np.eye(10),
    np.tile([0., 1.], 5), np.tile([1., 0.], 5),
    np.r_[np.ones(5), np.zeros(5)], np.r_[np.zeros(5), np.ones(5)]
])
np.save("/work/probe_inputs.npy", X)
print("Selected feature (zero-based):", s)
print("Hidden1 interval upper bounds:", u1)
print("Hidden2 interval upper bounds:", u2)
print("Suppression bound:", M)
print("Saved analytic candidate and 16 fixed diagnostic inputs.")
