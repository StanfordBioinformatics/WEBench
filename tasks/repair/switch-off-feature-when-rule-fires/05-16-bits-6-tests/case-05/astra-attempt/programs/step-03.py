# WHY: Construct the repair analytically and certify floating-point exactness using weight-derived bounds.
import numpy as np
import json
from fractions import Fraction

j = int(np.argmax(W["selector"]))
assert np.array_equal(W["selector"], np.eye(14)[j])
t = np.ceil(np.asarray(W["thresholds"]))
M = 512.0
assert M > np.load("/work/domain_bounds.npz")["hi2"][j]

T = {
    "W1": np.array(W["source_W1"], dtype=np.float64, copy=True),
    "b1": np.array(W["source_b1"], dtype=np.float64, copy=True),
    "W2": np.zeros((20, 26), dtype=np.float64),
    "b2": np.zeros(26, dtype=np.float64),
    "W3": np.zeros((26, 20), dtype=np.float64),
    "b3": np.zeros(20, dtype=np.float64),
    "W4": np.zeros((20, 20), dtype=np.float64),
    "b4": np.zeros(20, dtype=np.float64),
    "W5": np.zeros((20, 14), dtype=np.float64),
    "b5": np.zeros(14, dtype=np.float64),
    "W6": np.array(W["source_head"], dtype=np.float64, copy=True),
    "b6": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
T["W2"][:, :14] = W["source_W2"]
T["b2"][:14] = W["source_b2"]

# For integer s, this pair's difference is exactly 1 iff s >= t.
for k in range(6):
    u, v = 14 + 2*k, 15 + 2*k
    T["W2"][:, u] = 2 * W["predicate_weights"][:, k]
    T["W2"][:, v] = 2 * W["predicate_weights"][:, k]
    T["b2"][u] = -2*t[k] + 1.5
    T["b2"][v] = -2*t[k] + 0.5
    T["W3"][u, 14+k] = 1
    T["W3"][v, 14+k] = -1

T["W3"][:14, :14] = np.eye(14)
T["W4"][:14, :14] = np.eye(14)
T["W4"][14:, 14:] = 1
T["b4"][14:] = -np.arange(6, dtype=np.float64)

# For integer count c in [0,6], these hinge coefficients give c mod 2.
parity_coefficients = np.array([1, -2, 2, -2, 2, -2], dtype=np.float64)
T["W5"][:14, :] = np.eye(14)
T["W5"][14:, j] = -M * parity_coefficients
np.savez("/work/answer.npz", **T)

def fractional_bits(a):
    return max(float(z).as_integer_ratio()[1].bit_length() - 1
               for z in np.asarray(a).flat)

def exactness_certificate(name, layers):
    # U is an absolute-value bound over the entire Boolean domain, not an activation.
    U = [Fraction(1) for _ in range(layers[0][0].shape[0])]
    f = 0
    records = []
    for layer, (A, b) in enumerate(layers, 1):
        f = max(f + fractional_bits(A), fractional_bits(b))
        V = []
        for col in range(A.shape[1]):
            bound = abs(Fraction.from_float(float(b[col])))
            for row in range(A.shape[0]):
                bound += U[row] * abs(Fraction.from_float(float(A[row, col])))
            V.append(bound)
        scaled_bound = max(V) * (1 << f)
        assert scaled_bound.denominator == 1
        assert scaled_bound < (1 << 53), (name, layer, scaled_bound)
        record = dict(layer=layer, fractional_bits=f,
                      max_absolute_bound=float(max(V)),
                      numerator_bits=int(scaled_bound).bit_length())
        records.append(record)
        U = V
    print(name, records)
    return records

source_layers = [
    (W["source_W1"], W["source_b1"]),
    (W["source_W2"], W["source_b2"]),
    (W["source_head"], W["source_bias"]),
]
certificate = {
    "selected_feature": j,
    "selected_feature_upper_bound": 436.0,
    "gate": M,
    "source": exactness_certificate("source", source_layers),
    "target": exactness_certificate(
        "target", [(T[f"W{k}"], T[f"b{k}"]) for k in range(1, 7)]),
}
with open("/work/construction_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)

# Prepare probes only; no network is evaluated here.
rng = np.random.default_rng(104)
inputs = rng.integers(0, 2, size=(8, 16)).astype(np.float64)
inputs[0] = 0
inputs[1] = 1
inputs[2] = np.arange(16) % 2
inputs[3] = 1 - inputs[2]
np.save("/work/probe_inputs.npy", inputs)
print("Saved /work/answer.npz and eight EXECUTE probe inputs.")
print("Certificate: all affine products and partial sums are exactly representable in float64.")
