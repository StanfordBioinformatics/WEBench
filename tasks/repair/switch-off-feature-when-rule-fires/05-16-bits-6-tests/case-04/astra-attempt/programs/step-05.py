# WHY: Compare already-metered outputs with the task's intervention rule using
# the already-metered source activations; this does not fit or change weights.
import numpy as np
import json

with np.load("/work/supplied_weights.npz") as z:
    a = {k: z[k] for k in z.files}
with np.load("/work/pass_1.npz") as z:
    source = {k: z[k] for k in z.files}
with np.load("/work/pass_2.npz") as z:
    target = {k: z[k] for k in z.files}

scores = source["source__hidden1"] @ a["predicate_weights"]
bits = scores >= a["thresholds"]
odd = (bits.sum(axis=1) % 2).astype(bool)
j = int(np.argmax(a["selector"]))
correction = (odd * source["source__hidden2"][:, j])[:, None] * a["source_head"][j]
expected = source["source__outputs"] - correction
actual = target["answer__outputs"]
error = float(np.max(np.abs(actual - expected)))
assert error == 0.0

report = {
    "passes": [1, 2],
    "probe_count": len(odd),
    "odd_parity": odd.tolist(),
    "intervention_probe_count": int(odd.sum()),
    "preservation_probe_count": int((~odd).sum()),
    "nonzero_suppressions": int(np.count_nonzero(odd * source["source__hidden2"][:, j])),
    "maximum_absolute_error": error,
    "full_domain_execution_performed": False
}
print(json.dumps(report, indent=2))
with open("/work/probe_report.json", "w") as f:
    json.dump(report, f, indent=2)
