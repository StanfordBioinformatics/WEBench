# WHY: Construct the repair analytically from the supplied weights and certify
# domain-wide bounds; no network is evaluated on any particular input.
import numpy as np
import json

with np.load("/work/supplied_weights.npz") as z:
    a = {k: z[k] for k in z.files}

sW1, sb1 = a["source_W1"], a["source_b1"]
sW2, sb2 = a["source_W2"], a["source_b2"]
P, thresholds = a["predicate_weights"], a["thresholds"]
selector = a["selector"]
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.argmax(selector))
assert np.all(thresholds == np.floor(thresholds))

# Interval upper bounds valid for all x in [0,1]^16.
u1 = np.maximum(sb1 + np.maximum(sW1, 0).sum(axis=0), 0)
U = float(max(0.0, sb2[j] + u1 @ np.maximum(sW2[:, j], 0)))
M = float(1 << (max(1, int(np.ceil(U))) - 1).bit_length())
assert M >= U

t = {}
t["W1"], t["b1"] = sW1.copy(), sb1.copy()

# Layer 2: original h2 and two hinge functions for each integer score.
t["W2"] = np.zeros((20, 26), dtype=np.float64)
t["b2"] = np.zeros(26, dtype=np.float64)
t["W2"][:, :14] = sW2
t["b2"][:14] = sb2
for i in range(6):
    p, q = 14 + 2*i, 15 + 2*i
    t["W2"][:, p] = P[:, i]
    t["W2"][:, q] = P[:, i]
    t["b2"][p] = 1.0 - thresholds[i]
    t["b2"][q] = -thresholds[i]

# Layer 3: preserve h2 and obtain exact predicate bits.
t["W3"] = np.zeros((26, 20), dtype=np.float64)
t["b3"] = np.zeros(20, dtype=np.float64)
t["W3"][:14, :14] = np.eye(14)
for i in range(6):
    t["W3"][14 + 2*i, 14 + i] = 1.0
    t["W3"][15 + 2*i, 14 + i] = -1.0

# Layer 4: preserve h2 and compute ReLU(S-k), k=0,...,5,
# where S is the number of true predicates.
t["W4"] = np.zeros((20, 20), dtype=np.float64)
t["b4"] = np.zeros(20, dtype=np.float64)
t["W4"][:14, :14] = np.eye(14)
t["W4"][14:, 14:] = 1.0
t["b4"][14:] = -np.arange(6, dtype=np.float64)

# Layer 5: odd parity is [1,-2,2,-2,2,-2] times the six hinges.
# Only selected feature j receives the subtraction M*parity.
parity_coefficients = np.array([1, -2, 2, -2, 2, -2], dtype=np.float64)
t["W5"] = np.zeros((20, 14), dtype=np.float64)
t["b5"] = np.zeros(14, dtype=np.float64)
t["W5"][:14, :] = np.eye(14)
t["W5"][14:, j] = -M * parity_coefficients
t["W6"], t["b6"] = a["source_head"].copy(), a["source_bias"].copy()

# Conservative dyadic-grid/absolute-magnitude certificate. If each bounded
# dot product has fewer than 53 significant binary digits on its grid,
# its products and every possible partial sum are exactly representable.
def grid_exponent(arr):
    return max(float(v).as_integer_ratio()[1].bit_length() - 1
               for v in np.asarray(arr).flat)

def arithmetic_certificate(layers):
    bound = np.ones(16, dtype=np.float64)
    exponent = 0
    result = []
    for k, (mat, bias) in enumerate(layers, 1):
        exponent = max(exponent + grid_exponent(mat), grid_exponent(bias))
        bound = bound @ np.abs(mat) + np.abs(bias)
        scaled_bound = float(np.max(bound) * (2.0 ** exponent))
        assert scaled_bound < 2.0**53
        result.append({"layer": k, "grid_exponent": exponent,
                       "max_abs_bound": float(np.max(bound)),
                       "scaled_bound": scaled_bound})
    return result

source_cert = arithmetic_certificate([
    (sW1, sb1), (sW2, sb2), (a["source_head"], a["source_bias"])
])
target_cert = arithmetic_certificate([
    (t[f"W{k}"], t[f"b{k}"]) for k in range(1, 7)
])

np.savez("/work/answer.npz", **t)
metadata = {
    "selected_index_zero_based": j,
    "selected_activation_upper_bound": U,
    "suppression_constant": M,
    "source_arithmetic_certificate": source_cert,
    "target_arithmetic_certificate": target_cert,
}
with open("/work/design_certificate.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))

# Prepare probes without evaluating a network.
rng = np.random.default_rng(137)
inputs = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    np.eye(16)[:2],
    rng.integers(0, 2, size=(4, 16)),
]).astype(np.float64)
np.save("/work/probes.npy", inputs)
print("Saved /work/answer.npz and eight probe inputs.")
