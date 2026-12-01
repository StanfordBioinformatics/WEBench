# WHY: Compare already-metered results against the specified intervention; no network forward or fitting is performed.
import numpy as np

source = np.load("/work/pass_1.npz")
target = np.load("/work/pass_2.npz")
scores = source["source__hidden1"] @ np.asarray(W["predicate_weights"])
predicates = scores >= np.asarray(W["thresholds"])
intervene = np.logical_xor(predicates[:, 0], predicates[:, 1])
selected = int(np.argmax(W["selector"]))

expected = source["source__outputs"].copy()
expected[intervene] -= (
    source["source__hidden2"][intervene, selected, None]
    * np.asarray(W["source_head"])[selected, :]
)
actual = target["answer__outputs"]
error = np.max(np.abs(actual - expected))

print("Maximum absolute error on the 16 metered inputs:", float(error))
print("Predicate combinations observed:",
      np.unique(predicates.astype(int), axis=0).tolist())
print("Intervention inputs:", int(intervene.sum()))
print("Interventions with a positive selected feature:",
      int(np.count_nonzero(intervene & (source["source__hidden2"][:, selected] > 0))))
assert error == 0.0
