# WHY: Analyze already-metered results against the task rule, without running
# a network or changing any weights.
import numpy as np
import json

with np.load("/work/pass_1.npz") as f:
    source = {k: f[k] for k in f.files}
with np.load("/work/pass_2.npz") as f:
    target = {k: f[k] for k in f.files}

scores = source["source__hidden1"] @ W["predicate_weights"]
truths = scores >= W["thresholds"]
intervene = truths.sum(axis=1) % 2 == 1
j = int(np.argmax(W["selector"]))

# Correct the returned source outputs by removing exactly the selected
# feature's head contribution at intervention inputs.
expected = source["source__outputs"].copy()
expected -= (
    intervene.astype(np.float64)[:, None]
    * source["source__hidden2"][:, j:j+1]
    * W["source_head"][j:j+1, :]
)
errors = np.abs(target["answer__outputs"] - expected)
report = {
    "source_pass": 1,
    "target_pass": 2,
    "probe_count": int(len(intervene)),
    "max_absolute_error": float(errors.max()),
    "intervention_probes": int(intervene.sum()),
    "intervention_with_positive_selected_feature": int(np.sum(
        intervene & (source["source__hidden2"][:, j] > 0))),
    "preservation_with_positive_selected_feature": int(np.sum(
        ~intervene & (source["source__hidden2"][:, j] > 0))),
}
assert errors.max() == 0
with open("/work/probe_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
