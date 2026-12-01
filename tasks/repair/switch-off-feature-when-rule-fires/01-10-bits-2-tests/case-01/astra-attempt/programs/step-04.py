# WHY: Verify the already-built candidate against the repair specification using
# metered Pass 1 results only; this performs no network forward or weight fitting.
import numpy as np

with np.load("/work/pass_1.npz") as r:
    print("Result arrays:", r.files)
    h1 = r["source__hidden1"]
    h2 = r["source__hidden2"]
    original = r["source__outputs"]
    actual = r["answer__outputs"]

scores = h1 @ np.asarray(W["predicate_weights"])
predicates = scores >= np.asarray(W["thresholds"])
intervene = np.logical_xor(predicates[:, 0], predicates[:, 1])
j = int(np.argmax(W["selector"]))
correction = (
    intervene[:, None] * h2[:, j:j+1]
    * np.asarray(W["source_head"])[j:j+1, :]
)
expected = original - correction
errors = np.max(np.abs(actual - expected), axis=1)

print("Predicate scores:\n", scores)
print("Predicate truth values:\n", predicates.astype(int))
print("Interventions:", intervene.astype(int))
print("Per-input maximum absolute errors:", errors)
print("Maximum absolute error:", float(errors.max()))
assert np.array_equal(actual, expected)
print("All eight metered probes match exactly.")
