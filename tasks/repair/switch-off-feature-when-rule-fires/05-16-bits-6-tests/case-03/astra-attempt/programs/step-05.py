# WHY: Analyze EXECUTE results against the specified intervention rule;
# no network forward or fitting is performed.
import numpy as np
D = np.load("/work/source_arrays.npz")
S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
scores = S["source__hidden1"] @ D["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
predicate_bits = scores >= D["thresholds"]
odd = (predicate_bits.sum(axis=1) % 2) == 1
j = int(np.argmax(D["selector"]))
removed_contribution = (
    odd.astype(np.float64) * S["source__hidden2"][:, j]
)[:, None] * D["source_head"][j, :][None, :]
expected = S["source__outputs"] - removed_contribution
actual = T["answer__outputs"]
errors = np.max(np.abs(actual - expected), axis=1)
print("Predicate counts:", predicate_bits.sum(axis=1).tolist())
print("Intervention inputs:", int(odd.sum()))
print("Non-intervention inputs:", int((~odd).sum()))
print("Interventions with nonzero selected feature:",
      int(np.count_nonzero(odd & (S["source__hidden2"][:, j] > 0))))
print("Maximum measured error:", float(errors.max()))
print("Non-intervention outputs preserved exactly:",
      np.array_equal(actual[~odd], S["source__outputs"][~odd]))
assert np.array_equal(actual, expected)
