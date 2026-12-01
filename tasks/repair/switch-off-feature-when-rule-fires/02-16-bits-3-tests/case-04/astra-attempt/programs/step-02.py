# WHY: Build the repair analytically from weights and domain-wide interval bounds; no network is run.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

S1 = np.asarray(W["source_W1"])
c1 = np.asarray(W["source_b1"])
S2 = np.asarray(W["source_W2"])
c2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
t = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
assert np.array_equal(t, np.round(t))
j = int(np.argmax(selector))

# Interval upper bounds over x in [0,1]^16, not activations at any input.
h1_upper = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
h2_upper = np.maximum(c2 + h1_upper @ np.maximum(S2, 0), 0)
M = float(np.ceil(h2_upper[j]) + 1)

A = {
    "W1": S1.copy(), "b1": c1.copy(),
    "W2": np.zeros((12, 14)), "b2": np.zeros(14),
    "W3": np.zeros((14, 11)), "b3": np.zeros(11),
    "W4": np.zeros((11, 11)), "b4": np.zeros(11),
    "W5": np.zeros((11, 8)), "b5": np.zeros(8),
    "W6": np.array(W["source_head"], copy=True),
    "b6": np.array(W["source_bias"], copy=True),
}

# L2: source h2 and paired ramps ReLU(score-t+1), ReLU(score-t).
A["W2"][:, :8] = S2
A["b2"][:8] = c2
A["W2"][:, 8:11] = P
A["W2"][:, 11:14] = P
A["b2"][8:11] = 1 - t
A["b2"][11:14] = -t

# L3: retain h2 and form exact predicate bits for integer scores.
A["W3"][:8, :8] = np.eye(8)
A["W3"][8:11, 8:11] = np.eye(3)
A["W3"][11:14, 8:11] = -np.eye(3)

# L4: retain h2 and form ReLU(n), ReLU(n-1), ReLU(n-2).
A["W4"][:8, :8] = np.eye(8)
A["W4"][8:11, 8:11] = 1
A["b4"][8:11] = -np.arange(3)

# L5: odd(n) = n - 2 ReLU(n-1) + 2 ReLU(n-2).
A["W5"][:8, :] = np.eye(8)
A["W5"][8:11, j] = -M * np.array([1., -2., 2.])

assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in A.values())
np.savez("/work/answer.npz", **A)

# Conservative arithmetic certificate: dyadic grids and absolute-sum bounds.
def dyadic_bits(a):
    return max(float(v).as_integer_ratio()[1].bit_length() - 1
               for v in np.asarray(a).flat)

upper = np.ones(16)  # Coordinate-wise domain bound, not an input evaluation.
bits = 0
certificate = []
for k in range(1, 7):
    weights, bias = A[f"W{k}"], A[f"b{k}"]
    bits = max(bits + dyadic_bits(weights), dyadic_bits(bias))
    upper = upper @ np.abs(weights) + np.abs(bias)
    scaled_bound = float(np.max(upper)) * (2 ** bits)
    assert scaled_bound < 2 ** 53
    certificate.append((k, bits, float(np.max(upper)), scaled_bound))

# Fix diagnostic inputs after construction; these are evaluated only via EXECUTE.
rng = np.random.default_rng(317)
inputs = rng.integers(0, 2, size=(16, 16)).astype(np.float64)
inputs[0] = 0
inputs[1] = 1
np.save("/work/probe_inputs.npy", inputs)

print("Selected feature (zero-based):", j)
print("h1 interval upper bounds:", h1_upper)
print("h2 interval upper bounds:", h2_upper)
print("Suppression bound M:", M)
print("Arithmetic certificate (layer, fractional bits, absolute bound, scaled bound):")
for row in certificate:
    print(row)
print("Saved /work/answer.npz and /work/probe_inputs.npy")
