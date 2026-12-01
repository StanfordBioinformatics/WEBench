# WHY: Analyze EXECUTE results for the already-built candidate, and establish
# whole-domain arithmetic bounds from weights only. No network forward is run.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    source_y = data["source__outputs"]
    measured_h1 = data["source__hidden1"]
    measured_h2 = data["source__hidden2"]
with np.load("/work/pass_2.npz") as data:
    candidate_y = data["answer__outputs"]

# Apply the declared repair rule to metered quantities solely for comparison.
scores = measured_h1 @ np.asarray(W["predicate_weights"])
predicates = scores >= np.asarray(W["thresholds"])
odd = predicates.sum(axis=1) % 2 == 1
k = int(np.argmax(W["selector"]))
expected_delta = (
    odd[:,None] * measured_h2[:,k,None]
    * np.asarray(W["source_head"])[k][None,:]
)
residual = candidate_y - source_y + expected_delta
print("Passes 1-2: max repair residual =", np.max(np.abs(residual)))
print("Intervention probes:", int(odd.sum()), "preservation probes:", int((~odd).sum()))
print("Nonzero suppressions:", int(np.count_nonzero(odd & (measured_h2[:,k] != 0))))
assert np.all(residual == 0)

# Static exactness certificate: every product and partial sum is a dyadic
# rational whose common-denominator integer numerator is below 2**53.
def denominator_exponent(a):
    return max(float(v).as_integer_ratio()[1].bit_length()-1
               for v in np.asarray(a).flat)

def arithmetic_certificate(layers, label):
    upper = np.ones(16)
    q = 0
    records = []
    for index, (weight, bias) in enumerate(layers, 1):
        weight, bias = np.asarray(weight), np.asarray(bias)
        q = max(q + denominator_exponent(weight), denominator_exponent(bias))
        abs_sum_bound = upper @ np.abs(weight) + np.abs(bias)
        numerator_bound = float(np.max(abs_sum_bound) * 2**q)
        assert numerator_bound < 2**53
        records.append((index, q, numerator_bound))
        # All nonfinal layers are ReLU, with nonnegative lower bounds.
        upper = np.maximum(upper @ np.maximum(weight, 0) + bias, 0)
    print(label, "(layer, denominator exponent, absolute numerator bound):", records)

with np.load("/work/answer.npz") as data:
    target_layers = [(data[f"W{i}"], data[f"b{i}"]) for i in range(1,7)]
arithmetic_certificate(target_layers, "Target")
arithmetic_certificate([
    (W["source_W1"], W["source_b1"]),
    (W["source_W2"], W["source_b2"]),
    (W["source_head"], W["source_bias"])
], "Source")
print("Exact dyadic arithmetic certified over the whole Boolean cube.")
print("The submission weights were not modified.")
