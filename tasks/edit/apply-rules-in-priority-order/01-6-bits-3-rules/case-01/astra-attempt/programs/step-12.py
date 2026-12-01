# WHY: Check recorded EXECUTE results against the specification without evaluating or fitting a network.
import numpy as np

x = np.load("/work/all_inputs.npy")
source_parts, answer_parts = [], []
for p in range(1, 9):
    with np.load(f"/work/pass_{p}.npz") as z:
        source_parts.append(z["source__outputs"])
        answer_parts.append(z["answer__outputs"])
source = np.concatenate(source_parts, axis=0)
answer = np.concatenate(answer_parts, axis=0)

mask = np.asarray(W["rule_mask"])
value = np.asarray(W["rule_value"])
rule_out = np.asarray(W["rule_output"])
matches = np.all(
    (mask[None, :, :] == 0) | (x[:, None, :] == value[None, :, :]),
    axis=2
)
any_match = matches.any(axis=1)
first = matches.argmax(axis=1)
expected = source.copy()
expected[any_match, 0] = rule_out[first[any_match]]

error = np.abs(answer - expected)
print("Inputs checked:", len(x))
print("First-match counts:", [int(np.sum(any_match & (first == i))) for i in range(3)])
print("Unmatched inputs:", int(np.sum(~any_match)))
print("Maximum required-output error:", float(error.max()))
print("Maximum unmatched-source error:",
      float(np.abs(answer[~any_match] - source[~any_match]).max()))
assert error.max() <= 1e-7
print("All 64 inputs satisfy the required tolerance.")
