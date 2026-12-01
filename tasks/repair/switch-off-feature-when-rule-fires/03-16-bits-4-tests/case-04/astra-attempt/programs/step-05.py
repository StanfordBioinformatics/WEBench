# WHY: Analyze saved EXECUTE results against the specified intervention, and
# bound arithmetic over the whole input box. No network forward is performed.
import numpy as np

s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
assert np.all(scores == np.rint(scores))
counts = (scores >= W["thresholds"]).sum(axis=1)
odd = (counts % 2).astype(bool)
j = int(np.argmax(W["selector"]))
expected = (
    s["source__outputs"]
    - (odd * s["source__hidden2"][:, j])[:, None] * W["source_head"][j, :]
)
error = np.max(np.abs(t["answer__outputs"] - expected))
print("Passes 1 and 2: maximum specified-output error:", error)
print("Predicate true-counts:", counts.tolist())
print("Odd-parity inputs:", int(odd.sum()))
print("Odd-parity inputs with positive selected feature:",
      int(np.count_nonzero(odd & (s["source__hidden2"][:, j] > 0))))
print("Even-parity inputs with positive selected feature:",
      int(np.count_nonzero(~odd & (s["source__hidden2"][:, j] > 0))))
assert error == 0

# Static interval and dyadic-grid certificate. u is a vector of upper bounds,
# not an activation vector for an input.
T = np.load("/work/answer.npz")
def denominator_exponent(a):
    for d in range(30):
        scaled = np.ldexp(a, d)
        if np.all(scaled == np.rint(scaled)):
            return d
    raise AssertionError("Coefficient is not on the expected dyadic grid")

u = np.ones(16)
D = 0
for layer in range(1, 7):
    matrix, bias = T[f"W{layer}"], T[f"b{layer}"]
    D = max(D + denominator_exponent(matrix), denominator_exponent(bias))
    # Bounds every partial sum's absolute magnitude.
    absolute_sum_bound = u @ np.abs(matrix) + np.abs(bias)
    scaled_bound = float(np.max(absolute_sum_bound) * (2.0 ** D))
    assert scaled_bound < 2.0**53
    print(f"Layer {layer}: dyadic denominator 2^{D}; "
          f"maximum scaled absolute-sum bound {scaled_bound:g} < 2^53")
    # Zero is a lower bound for every hidden ReLU.
    if layer < 6:
        u = np.maximum(0.0, u @ np.maximum(matrix, 0.0) + bias)

print("All candidate arithmetic is exactly representable in float64 on the Boolean domain.")
