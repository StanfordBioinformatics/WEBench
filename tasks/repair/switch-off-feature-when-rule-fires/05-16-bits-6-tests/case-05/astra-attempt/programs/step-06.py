# WHY: Verify the already-built candidate against the repair rule using saved EXECUTE results; no fitting or forward execution.
import numpy as np
import json

source = np.load("/work/pass_1.npz")
target = np.load("/work/pass_2.npz")
scores = source["source__hidden1"] @ W["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
predicate_counts = (scores >= W["thresholds"]).sum(axis=1)
intervene = predicate_counts % 2
j = int(np.argmax(W["selector"]))
removed = intervene * source["source__hidden2"][:, j]
expected = source["source__outputs"] - removed[:, None] * W["source_head"][j]
error = np.abs(target["answer__outputs"] - expected)
print("True predicate counts:", predicate_counts.tolist())
print("Selected feature removed:", removed.tolist())
print("Maximum absolute probe error:", float(error.max()))
assert np.array_equal(target["answer__outputs"], expected)
with open("/work/probe_comparison.json", "w") as f:
    json.dump({"passes": [1, 2], "inputs": 8,
               "predicate_counts": predicate_counts.tolist(),
               "maximum_absolute_error": float(error.max())}, f, indent=2)
