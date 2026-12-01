# WHY: Verify the already-built candidate using metered results and the specified intervention rule.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source_y = f["source__outputs"]
    observed_h1 = f["source__hidden1"]
    observed_h2 = f["source__hidden2"]
with np.load("/work/pass_2.npz") as f:
    candidate_y = f["answer__outputs"]

scores = observed_h1 @ np.asarray(W["predicate_weights"])
predicates = scores >= np.asarray(W["thresholds"])
intervene = (predicates.sum(axis=1) % 2) == 1
j = int(np.argmax(W["selector"]))

# Remove only the selected feature's contribution from the returned source output.
removed_contribution = (
    (intervene * observed_h2[:, j])[:, None]
    * np.asarray(W["source_head"])[j, :][None, :]
)
required_y = source_y - removed_contribution
errors = np.abs(candidate_y - required_y)

print("Maximum absolute error on the 16 metered inputs:", float(errors.max()))
print("Intervention inputs:", int(intervene.sum()))
print("Non-intervention inputs:", int((~intervene).sum()))
print("Interventions with nonzero selected activation:",
      int(np.count_nonzero(intervene & (observed_h2[:, j] > 0))))
print("Observed predicate scores are integers:", bool(np.all(scores == np.round(scores))))
assert np.array_equal(candidate_y, required_y)
print("Exact probe agreement. Submission weights were not changed.")
