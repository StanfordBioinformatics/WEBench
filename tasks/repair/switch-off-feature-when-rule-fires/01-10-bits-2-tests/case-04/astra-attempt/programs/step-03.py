# WHY: Construct the repair analytically from weights, with interval bounds over the entire Boolean cube; no network is run.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = np.asarray(W["source_W1"])
a = np.asarray(W["source_b1"])
B = np.asarray(W["source_W2"])
b = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
T = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])

assert np.count_nonzero(selector) == 1
j = int(np.argmax(selector))
assert selector[j] == 1.0
cutoffs = np.ceil(T)

# Global interval bounds, not evaluations at any input.
L1 = np.maximum(a + np.minimum(A, 0).sum(axis=0), 0)
U1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
U2 = np.maximum(
    b + U1 @ np.maximum(B, 0) + L1 @ np.minimum(B, 0), 0
)
M = float(U2[j] + 1.0)

# Weight-lattice certificate that all predicate scores are integral.
assert np.array_equal(A, np.rint(A))
assert np.array_equal(a, np.rint(a))
lattice = np.gcd.reduce(
    np.abs(np.vstack([A, a]).astype(np.int64)), axis=0
)
assert np.array_equal(lattice[:, None] * P,
                      np.rint(lattice[:, None] * P))

out = {
    "W1": A.copy(),
    "b1": a.copy(),
    "W2": np.zeros((8, 10)),
    "b2": np.zeros(10),
    "W3": np.zeros((10, 8)),
    "b3": np.zeros(8),
    "W4": np.zeros((8, 8)),
    "b4": np.zeros(8),
    "W5": np.zeros((8, 6)),
    "b5": np.zeros(6),
    "W6": np.array(W["source_head"], copy=True),
    "b6": np.array(W["source_bias"], copy=True),
}
out["W2"][:, :6] = B
out["b2"][:6] = b
for i in range(2):
    u = 6 + 2*i
    out["W2"][:, u:u+2] = P[:, i:i+1]
    out["b2"][u] = 1.0 - cutoffs[i]
    out["b2"][u+1] = -cutoffs[i]

# p_i = ReLU(ReLU(s_i-t_i+1) - ReLU(s_i-t_i)).
out["W3"][:6, :6] = np.eye(6)
for i in range(2):
    out["W3"][6+2*i, 6+i] = 1.0
    out["W3"][7+2*i, 6+i] = -1.0

# q_plus = ReLU(p_0-p_1), q_minus = ReLU(p_1-p_0).
out["W4"][:6, :6] = np.eye(6)
out["W4"][6:, 6:] = [[1.0, -1.0], [-1.0, 1.0]]

# Selected feature becomes ReLU(h2_j - M*(q_plus+q_minus)).
out["W5"][:6, :] = np.eye(6)
out["W5"][6:, j] = -M

out = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
np.savez("/work/answer.npz", **out)

# Fixed diagnostic inputs, independent of any network behavior.
probes = np.vstack([
    np.zeros((1, 10)),
    np.ones((1, 10)),
    np.eye(10),
    np.tile([0, 1], (1, 5)),
    np.tile([1, 0], (1, 5)),
    np.array([[1,1,1,1,1,0,0,0,0,0],
              [0,0,0,0,0,1,1,1,1,1]])
]).astype(np.float64)
assert probes.shape == (16, 10)
np.save("/work/probes.npy", probes)

print("Selected feature (zero-based):", j)
print("First-layer lower/upper bounds:", L1, U1)
print("Second-layer upper bounds:", U2)
print("Gating constant:", M)
print("Integer lattice:", lattice)
print("Parameter count:", sum(v.size for v in out.values()))
print("Saved /work/answer.npz and /work/probes.npy")
