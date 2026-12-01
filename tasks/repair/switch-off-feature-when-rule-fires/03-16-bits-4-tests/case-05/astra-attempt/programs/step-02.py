# WHY: Construct the repair analytically and certify interval/arithmetic bounds;
# no network is evaluated on any input and no behavior is fitted.
import math
from fractions import Fraction
import numpy as np

F = lambda v: Fraction(float(v))
sw1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sw2 = np.asarray(W["source_W2"])
sb2 = np.asarray(W["source_b2"])
pw = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
selected = int(np.argmax(selector))
t = np.ceil(thresholds)

# Exact rational interval bounds over the entire Boolean cube.
h1_upper = [
    max(F(0), F(sb1[j]) + sum(max(F(0), F(v)) for v in sw1[:, j]))
    for j in range(14)
]
selected_upper = max(
    F(0),
    F(sb2[selected]) +
    sum(h1_upper[j] * max(F(0), F(sw2[j, selected])) for j in range(14))
)
M = float(math.ceil(selected_upper) + 1)
assert F(M) > selected_upper

A = {}
A["W1"] = sw1.copy()
A["b1"] = sb1.copy()

# Layer 2: original hidden2 plus two ramps for each predicate.
A["W2"] = np.zeros((14, 18), dtype=np.float64)
A["b2"] = np.zeros(18, dtype=np.float64)
A["W2"][:, :10] = sw2
A["b2"][:10] = sb2
for i in range(4):
    a, b = 10 + 2*i, 11 + 2*i
    A["W2"][:, a] = 2 * pw[:, i]
    A["W2"][:, b] = 2 * pw[:, i]
    A["b2"][a] = 1.5 - 2*t[i]
    A["b2"][b] = 0.5 - 2*t[i]
# Their difference is exactly the predicate indicator for integer scores.

# Layer 3: pass hidden2 and form relu(S-k), k=0,1,2,3,
# where S is the number of true predicates.
A["W3"] = np.zeros((18, 14), dtype=np.float64)
A["b3"] = np.zeros(14, dtype=np.float64)
A["W3"][:10, :10] = np.eye(10)
A["W3"][10::2, 10:14] = 1
A["W3"][11::2, 10:14] = -1
A["b3"][10:14] = -np.arange(4, dtype=np.float64)

# Layer 4: parity P = S - 2 relu(S-1) + 2 relu(S-2) - 2 relu(S-3).
# q=relu(2P-1) is 0 for even parity and 1 for odd parity.
A["W4"] = np.zeros((14, 14), dtype=np.float64)
A["b4"] = np.zeros(14, dtype=np.float64)
A["W4"][:10, :10] = np.eye(10)
A["W4"][10:14, 10] = [2, -4, 4, -4]
A["b4"][10] = -1

# Layer 5: selected feature becomes relu(hidden2[selected] - M*q).
A["W5"] = np.zeros((14, 10), dtype=np.float64)
A["b5"] = np.zeros(10, dtype=np.float64)
A["W5"][:10, :] = np.eye(10)
A["W5"][10, selected] = -M

A["W6"] = np.asarray(W["source_head"]).copy()
A["b6"] = np.asarray(W["source_bias"]).copy()

# Conservative rational interval certificates, not point evaluations.
# A common binary lattice and absolute-sum bounds certify exact float64
# products/additions when their scaled magnitudes remain below 2**53.
def fraction_bits(arr):
    return max(F(v).denominator.bit_length() - 1
               for v in np.asarray(arr).flat)

def certify(name, layers):
    upper = [F(1)] * 16
    bits = 0
    records = []
    for layer_index, (weights, bias, relu) in enumerate(layers, 1):
        next_bits = max(bits + fraction_bits(weights), fraction_bits(bias))
        absolute_bounds = [
            abs(F(bias[j])) +
            sum(upper[i] * abs(F(weights[i, j])) for i in range(len(upper)))
            for j in range(weights.shape[1])
        ]
        scaled_bound = max(absolute_bounds) * (1 << next_bits)
        assert scaled_bound < (1 << 53), (name, layer_index, scaled_bound)
        records.append((layer_index, next_bits, float(scaled_bound)))
        if relu:
            upper = [
                max(F(0), F(bias[j]) +
                    sum(upper[i] * max(F(0), F(weights[i, j]))
                        for i in range(len(upper))))
                for j in range(weights.shape[1])
            ]
        bits = next_bits
    print(name, "(layer, fractional bits, scaled absolute-sum bound):", records)

certify("source", [
    (sw1, sb1, True),
    (sw2, sb2, True),
    (np.asarray(W["source_head"]), np.asarray(W["source_bias"]), False)
])
certify("target", [
    (A[f"W{i}"], A[f"b{i}"], i < 6) for i in range(1, 7)
])

for key in A:
    A[key] = np.asarray(A[key], dtype=np.float64)
    assert np.all(np.isfinite(A[key]))
np.savez("/work/answer.npz", **A)

print("Selected feature:", selected)
print("Exact hidden1 interval upper bounds:", [str(v) for v in h1_upper])
print("Exact selected-hidden2 upper bound:", selected_upper)
print("Suppression coefficient M:", M)
print("Saved /work/answer.npz; parameters:", sum(v.size for v in A.values()))
