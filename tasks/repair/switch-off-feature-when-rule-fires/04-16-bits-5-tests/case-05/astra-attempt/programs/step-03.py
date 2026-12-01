# WHY: Construct the repair analytically, preserving the source head and all unselected features.
import numpy as np
a = np.load("/work/supplied_weights.npz")
R = {}
R["W1"] = a["source_W1"].copy()
R["b1"] = a["source_b1"].copy()

R["W2"] = np.zeros((16, 22), dtype=np.float64)
R["b2"] = np.zeros(22, dtype=np.float64)
R["W2"][:, :12] = a["source_W2"]
R["b2"][:12] = a["source_b2"]
thresholds = np.ceil(a["thresholds"])
for i in range(5):
    R["W2"][:, 12+2*i] = a["predicate_weights"][:, i]
    R["W2"][:, 13+2*i] = a["predicate_weights"][:, i]
    R["b2"][12+2*i] = 1 - thresholds[i]
    R["b2"][13+2*i] = -thresholds[i]

R["W3"] = np.zeros((22, 17), dtype=np.float64)
R["b3"] = np.zeros(17, dtype=np.float64)
R["W3"][:12, :12] = np.eye(12)
for i in range(5):
    R["W3"][12+2*i, 12+i] = 1
    R["W3"][13+2*i, 12+i] = -1

R["W4"] = np.zeros((17, 17), dtype=np.float64)
R["b4"] = np.zeros(17, dtype=np.float64)
R["W4"][:12, :12] = np.eye(12)
R["W4"][12:, 12:] = 1
R["b4"][12:] = -np.arange(5)

selector = a["selector"]
assert np.count_nonzero(selector) == 1 and selector.max() == 1
j = int(np.argmax(selector))
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
bound = max(0.0, float(a["source_b2"][j]
                       + hi1 @ np.maximum(a["source_W2"][:, j], 0)
                       + lo1 @ np.minimum(a["source_W2"][:, j], 0)))
M = 512.0
assert bound < M
R["W5"] = np.zeros((17, 12), dtype=np.float64)
R["b5"] = np.zeros(12, dtype=np.float64)
R["W5"][:12, :] = np.eye(12)
R["W5"][12:, j] = -M * np.array([1, -2, 2, -2, 2], dtype=np.float64)
R["W6"] = a["source_head"].copy()
R["b6"] = a["source_bias"].copy()
np.savez("/work/answer.npz", **R)
print("Saved answer; selected index:", j, "upper bound:", bound, "suppression:", M)

# This inspects coefficient lattices, not network behavior.
for name, v in R.items():
    q = next((q for q in range(31)
              if np.all(v * (2.0**q) == np.rint(v * (2.0**q)))), None)
    print(name, "shape", v.shape, "dyadic denominator exponent", q)

# Fixed probes are generated without evaluating or choosing weights from behavior.
rng = np.random.default_rng(104)
inputs = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    np.tile([0, 1], (1, 8)),
    np.tile([1, 0], (1, 8)),
    np.eye(16)[:4],
    1 - np.eye(16)[:4],
    rng.integers(0, 2, size=(4, 16))
]).astype(np.float64)
np.save("/work/probes.npy", inputs)
print("Saved 16 Boolean probes.")
