# WHY: Compare the fixed candidate with the repair defined from metered source results.
# Then perform global interval/grid analysis, not network evaluation on any input.
import numpy as np

s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
odd = (np.sum(scores >= W["thresholds"], axis=1) % 2).astype(bool)
j = int(np.argmax(W["selector"]))
removed = (odd * s["source__hidden2"][:, j])[:, None] * W["source_head"][j, :]
expected = s["source__outputs"] - removed
error = float(np.max(np.abs(t["answer__outputs"] - expected)))
print("Probe predicate scores:", scores)
print("Probe intervention flags:", odd)
print("Passes 1–2: maximum repair error on 8 inputs =", error)
assert error <= 1e-7

# Quarter-grid coefficients yield a 4^(-depth) grid for every intermediate.
# Absolute term-sum bounds certify that all products and partial sums are
# exactly representable in float64 throughout the complete Boolean domain.
T = np.load("/work/answer.npz")
assert all(np.all(4*a == np.round(4*a)) for a in T.values())
lower = np.zeros(16)
upper = np.ones(16)
for depth in range(1, 7):
    matrix, bias = T[f"W{depth}"], T[f"b{depth}"]
    term_sum_bound = np.maximum(np.abs(lower), np.abs(upper)) @ np.abs(matrix) + np.abs(bias)
    scaled_bound = float(np.max(term_sum_bound)) * (4 ** depth)
    assert scaled_bound < 2**53
    pos, neg = np.maximum(matrix, 0), np.minimum(matrix, 0)
    next_lower = lower @ pos + upper @ neg + bias
    next_upper = upper @ pos + lower @ neg + bias
    if depth <= 5:
        next_lower = np.maximum(next_lower, 0)
        next_upper = np.maximum(next_upper, 0)
    lower, upper = next_lower, next_upper
    print(f"Layer {depth}: grid-scaled absolute-sum bound {scaled_bound:g} < 2^53")
print("Certified exact dyadic arithmetic for the construction over the full domain.")
