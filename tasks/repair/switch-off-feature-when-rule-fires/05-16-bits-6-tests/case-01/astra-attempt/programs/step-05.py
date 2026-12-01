# WHY: Analyze only recorded EXECUTE results, then propagate whole-domain
# interval bounds to certify arithmetic range. This runs no network and fits nothing.
import numpy as np

S = dict(np.load("/work/source_arrays.npz"))
T = dict(np.load("/work/answer.npz"))
P1 = dict(np.load("/work/pass_1.npz"))
P2 = dict(np.load("/work/pass_2.npz"))
j = int(np.argmax(S["selector"]))

# Compare recorded measurements using the task's intervention rule.
scores = P1["source__hidden1"] @ S["predicate_weights"]
assert np.all(scores == np.rint(scores))
odd = ((scores >= S["thresholds"]).sum(axis=1) % 2).astype(bool)
removed_contribution = (
    odd[:, None] * P1["source__hidden2"][:, j:j+1] * S["source_head"][j]
)
expected = P1["source__outputs"] - removed_contribution
error = float(np.max(np.abs(P2["answer__outputs"] - expected)))
print("Recorded-pass comparison:")
print("  Odd-parity intervention mask:", odd.tolist())
print("  Maximum absolute repair error:", error)
print("  Nonzero suppressions:", int(np.count_nonzero(
    odd & (P1["source__hidden2"][:, j] > 0))))
assert error == 0.0

def dyadic_exponent(a):
    for q in range(30):
        z = np.ldexp(a, q)
        if np.all(z == np.rint(z)):
            return q
    raise ValueError("Unexpected nondyadic coefficient")

def interval_arithmetic_certificate(layers, label):
    # These intervals describe the entire continuous cube, not sample inputs.
    lo = np.zeros(16)
    hi = np.ones(16)
    grid_exp = 0
    largest_scaled_sum = 0.0
    for index, (weight, bias) in enumerate(layers, 1):
        next_exp = max(grid_exp + dyadic_exponent(weight),
                       dyadic_exponent(bias))
        abs_input_bound = np.maximum(np.abs(lo), np.abs(hi))
        abs_sum_bound = abs_input_bound @ np.abs(weight) + np.abs(bias)
        scaled_bound = float(np.ldexp(abs_sum_bound, next_exp).max())
        assert scaled_bound < 2**53
        largest_scaled_sum = max(largest_scaled_sum, scaled_bound)
        wp, wn = np.maximum(weight, 0), np.minimum(weight, 0)
        next_lo = lo @ wp + hi @ wn + bias
        next_hi = hi @ wp + lo @ wn + bias
        if index < len(layers):
            next_lo = np.maximum(next_lo, 0)
            next_hi = np.maximum(next_hi, 0)
        lo, hi, grid_exp = next_lo, next_hi, next_exp
    print(label, "largest absolute dyadic-scaled accumulation bound:",
          largest_scaled_sum, "< 2^53")
    print(label, "output dyadic denominator exponent:", grid_exp)

interval_arithmetic_certificate(
    [(S["source_W1"], S["source_b1"]),
     (S["source_W2"], S["source_b2"]),
     (S["source_head"], S["source_bias"])], "Source")
interval_arithmetic_certificate(
    [(T[f"W{k}"], T[f"b{k}"]) for k in range(1, 7)], "Target")
print("Algebraic construction and dyadic bounds cover all Boolean inputs.")
print("Only the eight recorded inputs were empirically tested.")
