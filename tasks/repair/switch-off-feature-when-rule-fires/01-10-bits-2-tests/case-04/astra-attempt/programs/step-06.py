# WHY: Validate the fixed candidate using only saved EXECUTE measurements; do not evaluate a network or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source_y = f["source__outputs"]
    h1 = f["source__hidden1"]
    h2 = f["source__hidden2"]
with np.load("/work/pass_2.npz") as f:
    candidate_y = f["answer__outputs"]

scores = h1 @ np.asarray(W["predicate_weights"])
truth = scores >= np.asarray(W["thresholds"])
intervene = np.logical_xor(truth[:, 0], truth[:, 1])
j = int(np.argmax(W["selector"]))
correction = (
    intervene[:, None] * h2[:, j:j+1]
    * np.asarray(W["source_head"])[j:j+1, :]
)
expected_y = source_y - correction
errors = np.abs(candidate_y - expected_y)

print("Maximum error on the 16 metered probes:", errors.max())
print("Predicate-pattern counts:",
      {str(tuple(p)): int(np.all(truth == p, axis=1).sum())
       for p in ([False,False], [False,True], [True,False], [True,True])})
print("Interventions with a positive selected feature:",
      int(np.count_nonzero(intervene & (h2[:, j] > 0))))
print("Preserved cases with a positive selected feature:",
      int(np.count_nonzero(~intervene & (h2[:, j] > 0))))
print("Observed predicate scores:\n", scores)
assert np.array_equal(scores, np.rint(scores))
assert errors.max() == 0.0
print("Candidate weights were not changed.")
