# WHY: Compile the analytical predicate/parity/gating circuit and certify it with
# weight-only lattice and interval analysis. No network inputs are evaluated.
import numpy as np

S = {k: np.array(W[k], dtype=np.float64, copy=True) for k in W.keys()}
A1, c1 = S["source_W1"], S["source_b1"]
A2, c2 = S["source_W2"], S["source_b2"]
P, thresholds = S["predicate_weights"], S["thresholds"]
selector = S["selector"]
assert np.count_nonzero(selector) == 1 and selector.max() == 1
j = int(np.argmax(selector))

def dyadic_exponent(a):
    for d in range(31):
        scaled = np.ldexp(a, d)
        if np.array_equal(scaled, np.rint(scaled)):
            return d
    raise ValueError("Dyadic grid not certified within 30 bits")

# Every h1 coordinate lies on its corresponding grid, including after ReLU.
d1 = max(dyadic_exponent(A1), dyadic_exponent(c1))
lattice_data = np.ldexp(np.vstack([A1, c1]), d1)
assert np.array_equal(lattice_data, np.rint(lattice_data))
grids = np.gcd.reduce(np.abs(lattice_data).astype(np.int64), axis=0) / (2**d1)
score_lattice = grids[:, None] * P
assert np.array_equal(score_lattice, np.rint(score_lattice))
print("Certified integer predicate scores; h1 grids:", grids)

# Domain interval bound for the selected second-layer feature.
lower1 = np.maximum(c1 + np.minimum(A1, 0).sum(axis=0), 0)
upper1 = np.maximum(c1 + np.maximum(A1, 0).sum(axis=0), 0)
upper2 = np.maximum(
    c2 + upper1 @ np.maximum(A2, 0) + lower1 @ np.minimum(A2, 0), 0
)
M = 256.0
assert upper2[j] < M
print("Selected index:", j, "upper bound:", upper2[j], "suppression constant:", M)

T = {"W1": A1.copy(), "b1": c1.copy()}

# Layer 2: source h2, followed by two threshold hinges per predicate.
T["W2"] = np.zeros((16, 22), dtype=np.float64)
T["b2"] = np.zeros(22, dtype=np.float64)
T["W2"][:, :12] = A2
T["b2"][:12] = c2
cutoffs = np.ceil(thresholds)
for i in range(5):
    a, b = 12 + 2*i, 13 + 2*i
    T["W2"][:, a] = P[:, i]
    T["W2"][:, b] = P[:, i]
    T["b2"][a] = 1.0 - cutoffs[i]
    T["b2"][b] = -cutoffs[i]

# Layer 3: carry h2; hinge differences are exact Boolean indicators.
T["W3"] = np.zeros((22, 17), dtype=np.float64)
T["b3"] = np.zeros(17, dtype=np.float64)
T["W3"][:12, :12] = np.eye(12)
for i in range(5):
    T["W3"][12 + 2*i, 12 + i] = 1.0
    T["W3"][13 + 2*i, 12 + i] = -1.0

# Layer 4: carry h2; encode ReLU(count-k), k=0,...,4.
T["W4"] = np.zeros((17, 17), dtype=np.float64)
T["b4"] = np.zeros(17, dtype=np.float64)
T["W4"][:12, :12] = np.eye(12)
T["W4"][12:, 12:] = 1.0
T["b4"][12:] = -np.arange(5, dtype=np.float64)

# Parity is z0 - 2*z1 + 2*z2 - 2*z3 + 2*z4 for integer count 0,...,5.
# Layer 5 suppresses only h2[j] when parity is one.
T["W5"] = np.zeros((17, 12), dtype=np.float64)
T["b5"] = np.zeros(12, dtype=np.float64)
T["W5"][:12, :] = np.eye(12)
T["W5"][12:, j] = -M * np.array([1., -2., 2., -2., 2.])
T["W6"] = S["source_head"].copy()
T["b6"] = S["source_bias"].copy()

# Conservative bounds certify that all dyadic affine arithmetic stays exact
# in float64, including arbitrary summation order.
def certify_arithmetic(name, layers):
    upper = np.ones(16, dtype=np.float64)
    denominator_bits = 0
    for layer, (A, b) in enumerate(layers, 1):
        denominator_bits = max(
            denominator_bits + dyadic_exponent(A), dyadic_exponent(b)
        )
        absolute_sum_bound = upper @ np.abs(A) + np.abs(b)
        integer_magnitude_bound = np.ldexp(
            absolute_sum_bound.max(), denominator_bits
        )
        assert integer_magnitude_bound < 2**52
        print(name, "layer", layer, "grid bits", denominator_bits,
              "scaled absolute-sum bound", float(integer_magnitude_bound))
        upper = np.maximum(upper @ np.maximum(A, 0) + b, 0)

certify_arithmetic("source", [
    (A1, c1), (A2, c2), (S["source_head"], S["source_bias"])
])
certify_arithmetic("target", [
    (T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)
])

assert set(T) == {f"{prefix}{i}" for prefix in ("W", "b") for i in range(1, 7)}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in T.values())
assert sum(a.size for a in T.values()) == 1585
np.savez("/work/answer.npz", **T)
print("Saved /work/answer.npz")
