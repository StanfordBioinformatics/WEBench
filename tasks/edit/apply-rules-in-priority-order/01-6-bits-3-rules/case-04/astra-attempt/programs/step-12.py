# WHY: Audit the already-built candidate using only saved EXECUTE outputs
# and the task's rule predicates; no network evaluation or weight fitting.
import numpy as np

X = np.load("/work/verification_inputs.npy")
source_parts = []
answer_parts = []
for k in range(1, 9):
    with np.load(f"/work/pass_{k}.npz") as z:
        source_parts.append(z["source__outputs"])
        answer_parts.append(z["answer__outputs"])

source = np.concatenate(source_parts, axis=0)
answer = np.concatenate(answer_parts, axis=0)
assert source.shape == answer.shape == (64, 1)

mask = np.asarray(W["rule_mask"])
value = np.asarray(W["rule_value"])
rule_output = np.asarray(W["rule_output"])

expected = source.copy()
owner = np.full(64, -1, dtype=int)
for i in range(3):
    matches = np.all((mask[i] == 0) | (X == value[i]), axis=1)
    selected = matches & (owner == -1)
    expected[selected, 0] = rule_output[i]
    owner[selected] = i

error = np.abs(answer - expected)[:, 0]
print("Verified inputs:", len(X))
print("First-match counts:", [int(np.sum(owner == i)) for i in range(3)])
print("Unmatched count:", int(np.sum(owner == -1)))
print("Maximum absolute error:", float(error.max()))
print("Maximum unmatched error:", float(error[owner == -1].max()))
assert np.all(error <= 1e-7)
