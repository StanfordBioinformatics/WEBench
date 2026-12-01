# WHY: Analyze only saved EXECUTE results against the task's intervention rule;
# this does not evaluate a network or fit/change the constructed weights.
import numpy as np
s = np.load("/work/pass_1.npz")
a = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
counts = (scores >= W["thresholds"]).sum(axis=1)
odd = (counts % 2).astype(bool)
j = int(np.flatnonzero(W["selector"])[0])
removed = odd * s["source__hidden2"][:, j]
expected = s["source__outputs"] - removed[:, None] * W["source_head"][j]
actual = a["answer__outputs"]
error = np.abs(actual - expected)
print("Predicate counts:", counts.tolist())
print("Intervention cases:", int(odd.sum()))
print("Cases with a nonzero feature suppressed:", int(np.count_nonzero(removed)))
print("Maximum absolute output error:", float(error.max()))
print("Maximum preservation error on nonintervention cases:",
      float(np.abs(actual[~odd] - s["source__outputs"][~odd]).max()))
assert np.array_equal(actual, expected)
print("All 16 metered comparisons match exactly. Weights remain unchanged.")
