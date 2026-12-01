# WHY: Analyze EXECUTE passes 1–8 against the prioritized-rule specification, without running a network or fitting weights.
import numpy as np

X = np.load("/work/all_inputs.npy")
with np.load("/work/rules_for_verification.npz") as rules:
    mask = rules["mask"]
    value = rules["value"]
    rule_outputs = rules["outputs"]

source_parts = []
answer_parts = []
for k in range(1, 9):
    with np.load(f"/work/pass_{k}.npz") as result:
        source_parts.append(result["source__outputs"])
        answer_parts.append(result["answer__outputs"])

source_outputs = np.concatenate(source_parts, axis=0).reshape(-1)
answer_outputs = np.concatenate(answer_parts, axis=0).reshape(-1)
assert X.shape == (64, 6)
assert source_outputs.shape == answer_outputs.shape == (64,)
assert np.unique(X, axis=0).shape[0] == 64

matches = np.all(
    (mask[None, :, :] == 0) |
    (X[:, None, :] == value[None, :, :]),
    axis=2
)
expected = source_outputs.copy()
unmatched = np.ones(64, dtype=bool)
counts = []
for i in range(len(rule_outputs)):
    selected = unmatched & matches[:, i]
    expected[selected] = rule_outputs[i]
    counts.append(int(selected.sum()))
    unmatched[selected] = False

errors = np.abs(answer_outputs - expected)
print("Inputs verified:", len(errors))
print("Selected counts by rule:", counts)
print("Unchanged source inputs:", int(unmatched.sum()))
print("Inputs matching multiple rules:", int((matches.sum(axis=1) > 1).sum()))
print("Maximum absolute error:", float(errors.max()))
assert np.all(errors <= 1e-7)
print("Exhaustive verification passed. No weights were changed.")
