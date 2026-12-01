# WHY: Construct the repair algebraically from weights and certify global bounds;
# no network is evaluated on any input.
import numpy as np
import json

A1 = np.array(W["source_W1"], dtype=np.float64)
a1 = np.array(W["source_b1"], dtype=np.float64)
A2 = np.array(W["source_W2"], dtype=np.float64)
a2 = np.array(W["source_b2"], dtype=np.float64)
P = np.array(W["predicate_weights"], dtype=np.float64)
t = np.ceil(np.array(W["thresholds"], dtype=np.float64))
selector = np.asarray(W["selector"])
assert np.count_nonzero(selector) == 1 and selector.max() == 1
j = int(np.argmax(selector))

# Weight-only certificate that predicate scores are integral on Boolean inputs.
assert np.all(A1 == np.rint(A1)) and np.all(a1 == np.rint(a1))
g = np.gcd.reduce(np.abs(np.vstack([A1, a1])).astype(np.int64), axis=0)
assert np.all(g[:, None] * P == np.rint(g[:, None] * P))

# Independent-coordinate interval upper bounds over the entire Boolean cube.
upper1 = np.maximum(a1 + np.maximum(A1, 0).sum(axis=0), 0)
upper2 = np.maximum(a2 + upper1 @ np.maximum(A2, 0), 0)
M = float(2 ** int(np.ceil(np.log2(max(1.0, upper2[j])))))
assert M >= upper2[j]

T = {"W1": A1, "b1": a1}
T["W2"] = np.zeros((16, 22), dtype=np.float64)
T["W2"][:, :12] = A2
T["W2"][:, 12:17] = P
T["W2"][:, 17:22] = P
T["b2"] = np.concatenate([a2, 1 - t, -t])

# Indicator: ReLU(score-t+1) - ReLU(score-t), exactly 0 or 1.
T["W3"] = np.zeros((22, 17), dtype=np.float64)
T["W3"][:12, :12] = np.eye(12)
for i in range(5):
    T["W3"][12+i, 12+i] = 1
    T["W3"][17+i, 12+i] = -1
T["b3"] = np.zeros(17, dtype=np.float64)

# Five hinges of the number of true predicates.
T["W4"] = np.zeros((17, 17), dtype=np.float64)
T["W4"][:12, :12] = np.eye(12)
T["W4"][12:, 12:] = 1
T["b4"] = np.concatenate([np.zeros(12), -np.arange(5, dtype=np.float64)])

# Odd parity = hinge_0 - 2*hinge_1 + 2*hinge_2 - 2*hinge_3 + 2*hinge_4.
T["W5"] = np.zeros((17, 12), dtype=np.float64)
T["W5"][:12, :] = np.eye(12)
T["W5"][12:, j] = -M * np.array([1, -2, 2, -2, 2], dtype=np.float64)
T["b5"] = np.zeros(12, dtype=np.float64)
T["W6"] = np.array(W["source_head"], dtype=np.float64)
T["b6"] = np.array(W["source_bias"], dtype=np.float64)

# Global absolute-sum bounds certify exact dyadic float64 arithmetic.
# These are interval bounds, not activations for particular inputs.
def dyadic_exponent(a):
    for e in range(32):
        z = np.ldexp(a, e)
        if np.all(z == np.rint(z)):
            return e
    raise ValueError("Unexpected non-dyadic coefficient")

abs_bound = np.ones(16)
grid_exponent = 0
roundoff_certificate = []
for layer in range(1, 7):
    weight, bias = T[f"W{layer}"], T[f"b{layer}"]
    grid_exponent = max(grid_exponent + dyadic_exponent(weight),
                        dyadic_exponent(bias))
    abs_bound = abs_bound @ np.abs(weight) + np.abs(bias)
    scaled_bound = float(np.max(np.ldexp(abs_bound, grid_exponent)))
    assert scaled_bound < 2**53
    roundoff_certificate.append([layer, grid_exponent, scaled_bound])

np.savez("/work/answer.npz", **T)
certificate = {
    "selected_feature_zero_based": j,
    "selected_feature_upper_bound": float(upper2[j]),
    "suppression_constant": M,
    "predicate_lattice_gcds": g.tolist(),
    "exact_dyadic_arithmetic_bounds": roundoff_certificate,
}
with open("/work/repair_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)

# Generate probe inputs only; no forward computation.
rng = np.random.default_rng(20260717)
probes = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    np.eye(16)[[0, 5, 10, 15]],
    1 - np.eye(16)[[0, 5, 10, 15]],
    rng.integers(0, 2, size=(6, 16)),
]).astype(np.float64)
np.save("/work/probe_inputs.npy", probes)
print(json.dumps(certificate, indent=2))
print("Saved answer and 16 probe inputs; no networks executed.")
