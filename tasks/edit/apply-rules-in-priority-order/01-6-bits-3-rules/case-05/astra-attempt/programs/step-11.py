# WHY: Check the fixed construction using saved EXECUTE results only;
# this does not evaluate networks or fit weights.
import numpy as np

spec = np.load("/work/rule_spec.npz")
first = spec["first"]
rule_output = spec["rule_output"]

source_parts, target_parts = [], []
for i in range(1, 9):
    with np.load(f"/work/pass_{i}.npz") as p:
        source_parts.append(p["source__outputs"].reshape(-1))
        target_parts.append(p["answer__outputs"].reshape(-1))

source = np.concatenate(source_parts)
target = np.concatenate(target_parts)
assert source.shape == target.shape == first.shape == (64,)

matched = first >= 0
expected = source.copy()
expected[matched] = rule_output[first[matched]]
error = np.abs(target - expected)

print("Verified inputs:", len(error))
print("Maximum absolute error:", error.max())
print("Unmatched preservation error:", error[~matched].max())
print("Matched-rule error:", error[matched].max())
assert np.all(error <= 1e-7)
