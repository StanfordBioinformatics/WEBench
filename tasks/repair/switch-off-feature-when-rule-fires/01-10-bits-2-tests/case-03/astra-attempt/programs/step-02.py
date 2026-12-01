# WHY: Construct the repair algebraically, using interval bounds over the whole input box rather than network evaluations.
import numpy as np

S1 = np.asarray(W["source_W1"])
c1 = np.asarray(W["source_b1"])
S2 = np.asarray(W["source_W2"])
c2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
t = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])
j = int(np.argmax(selector))
assert np.array_equal(selector, np.eye(6)[j])

# Coordinate-wise interval bounds for x in [0,1]^10.
u1 = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
u2 = np.maximum(c2 + u1 @ np.maximum(S2, 0), 0)
M = float(np.ceil(u2[j]) + 1)

A = {}
A["W1"] = S1.copy()
A["b1"] = c1.copy()

# Six source features and four threshold hinges.
A["W2"] = np.zeros((8, 10))
A["b2"] = np.zeros(10)
A["W2"][:, :6] = S2
A["b2"][:6] = c2
for i in range(2):
    a = 6 + 2*i
    A["W2"][:, a:a+2] = P[:, i:i+1]
    A["b2"][a:a+2] = [1 - t[i], -t[i]]

# On integer scores, ReLU(s-t+1)-ReLU(s-t) is exactly the predicate.
A["W3"] = np.zeros((10, 8))
A["b3"] = np.zeros(8)
A["W3"][:6, :6] = np.eye(6)
for i in range(2):
    A["W3"][6 + 2*i, 6+i] = 1
    A["W3"][7 + 2*i, 6+i] = -1

# XOR = ReLU(p-q) + ReLU(q-p).
A["W4"] = np.zeros((8, 8))
A["b4"] = np.zeros(8)
A["W4"][:6, :6] = np.eye(6)
A["W4"][6:, 6:] = [[1, -1], [-1, 1]]

# Suppress only the selected feature when XOR is one.
A["W5"] = np.zeros((8, 6))
A["b5"] = np.zeros(6)
A["W5"][:6, :] = np.eye(6)
A["W5"][6:, j] = -M

A["W6"] = np.asarray(W["source_head"]).copy()
A["b6"] = np.asarray(W["source_bias"]).copy()

shapes = {
    "W1": (10,8), "b1": (8,), "W2": (8,10), "b2": (10,),
    "W3": (10,8), "b3": (8,), "W4": (8,8), "b4": (8,),
    "W5": (8,6), "b5": (6,), "W6": (6,2), "b6": (2,)
}
for k, shape in shapes.items():
    A[k] = np.asarray(A[k], dtype=np.float64)
    assert A[k].shape == shape
    assert np.isfinite(A[k]).all()

np.savez("/work/answer.npz", **A)
print("Selected feature (zero-based):", j)
print("Hidden1 interval upper bounds:", u1)
print("Selected hidden2 upper bound:", u2[j])
print("Suppression constant:", M)
print("Saved /work/answer.npz; parameters:", sum(v.size for v in A.values()))
