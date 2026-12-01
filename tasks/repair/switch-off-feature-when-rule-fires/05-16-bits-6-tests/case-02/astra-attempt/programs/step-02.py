# WHY: Construct the analytic repair, then certify exact float64 arithmetic using
# domain-wide dyadic bounds—not evaluations on individual inputs.
import numpy as np
from fractions import Fraction

a = np.load("/work/supplied_weights.npz")
bounds = np.load("/work/domain_bounds.npz")
k = int(np.argmax(a["selector"]))
assert np.count_nonzero(a["selector"]) == 1 and a["selector"][k] == 1
cut = np.ceil(a["thresholds"])
M = 128.0
assert M > bounds["U2"][k]

t = {
    "W1": a["source_W1"].copy(),
    "b1": a["source_b1"].copy(),
    "W2": np.zeros((20, 26)),
    "b2": np.zeros(26),
    "W3": np.zeros((26, 20)),
    "b3": np.zeros(20),
    "W4": np.zeros((20, 20)),
    "b4": np.zeros(20),
    "W5": np.zeros((20, 14)),
    "b5": np.zeros(14),
    "W6": a["source_head"].copy(),
    "b6": a["source_bias"].copy(),
}

# Layer 2: preserve source hidden2; compute two hinges per predicate.
t["W2"][:, :14] = a["source_W2"]
t["b2"][:14] = a["source_b2"]
t["W2"][:, 14:20] = a["predicate_weights"]
t["W2"][:, 20:26] = a["predicate_weights"]
t["b2"][14:20] = 1.0 - cut
t["b2"][20:26] = -cut

# Layer 3: on integer scores, these hinge differences are exact predicate bits.
t["W3"][:14, :14] = np.eye(14)
t["W3"][14:20, 14:20] = np.eye(6)
t["W3"][20:26, 14:20] = -np.eye(6)

# Layer 4: preserve source features and form ReLU(number_true - j), j=0,...,5.
t["W4"][:14, :14] = np.eye(14)
t["W4"][14:20, 14:20] = 1.0
t["b4"][14:20] = -np.arange(6, dtype=np.float64)

# Layer 5: alternating hinge coefficients give odd parity on integer counts.
parity_coefficients = np.array([1., -2., 2., -2., 2., -2.])
t["W5"][:14, :14] = np.eye(14)
t["W5"][14:20, k] = -M * parity_coefficients

assert all(v.dtype == np.float64 for v in t.values())

# For a common dyadic grid 2^-q, an absolute-sum bound below 2^53 grid
# units certifies every product and partial sum is exactly representable.
def dyadic_exponent(v):
    return max(Fraction(float(x)).denominator.bit_length() - 1
               for x in np.asarray(v).flat)

def bound_step(U, q, matrix, bias):
    qw, qb = dyadic_exponent(matrix), dyadic_exponent(bias)
    qnext = max(q + qw, qb)
    next_U = [
        abs(Fraction(float(bias[j]))) +
        sum((U[i] * abs(Fraction(float(matrix[i, j])))
             for i in range(matrix.shape[0])), Fraction(0))
        for j in range(matrix.shape[1])
    ]
    largest_grid_bound = max(next_U) * (1 << qnext)
    assert largest_grid_bound < (1 << 53), "Exact-arithmetic certificate failed"
    return next_U, qnext, largest_grid_bound

U, q = [Fraction(1)] * 16, 0
for i in range(1, 7):
    U, q, B = bound_step(U, q, t[f"W{i}"], t[f"b{i}"])
    print(f"Target layer {i}: grid exponent {q}, absolute-sum grid bound {B}")

U1, q1, _ = bound_step([Fraction(1)] * 16, 0,
                       a["source_W1"], a["source_b1"])
Us, qs, _ = bound_step(U1, q1, a["source_W2"], a["source_b2"])
bound_step(Us, qs, a["source_head"], a["source_bias"])
bound_step(U1, q1, a["predicate_weights"], np.zeros(6))
print("Source, predicates, and target: global exact-arithmetic certificates passed.")

np.savez("/work/answer.npz", **t)
print("Saved /work/answer.npz; selected feature", k,
      "; suppression bound", bounds["U2"][k], "; gate strength", M)
