# WHY: Compare only measured EXECUTE outputs across all 128 Boolean inputs against the edit specification.
import numpy as np
import json

domain = np.load("/work/validation_inputs.npy")
source_parts, answer_parts = [], []
for p in range(2, 18):
    with np.load(f"/work/pass_{p}.npz") as measured:
        source_parts.append(measured["source__outputs"])
        answer_parts.append(measured["answer__outputs"])

source = np.concatenate(source_parts, axis=0)
answer = np.concatenate(answer_parts, axis=0)
assert source.shape == answer.shape == (128, 1)
assert np.unique(domain, axis=0).shape[0] == 128

required = source.copy()
edited = np.zeros(128, dtype=bool)
for x, target in zip(W["edit_inputs"], W["edit_targets"]):
    rows = np.all(domain == x, axis=1)
    assert rows.sum() == 1
    required[rows] = target
    edited |= rows

errors = np.abs(answer - required)
report = {
    "inputs_checked": 128,
    "edited_inputs": int(edited.sum()),
    "unchanged_inputs": int((~edited).sum()),
    "max_absolute_error": float(errors.max()),
    "max_edit_error": float(errors[edited].max()),
    "max_preservation_error": float(errors[~edited].max()),
    "exact_equality": bool(np.array_equal(answer, required)),
}
assert report["exact_equality"]
with open("/work/validation_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
