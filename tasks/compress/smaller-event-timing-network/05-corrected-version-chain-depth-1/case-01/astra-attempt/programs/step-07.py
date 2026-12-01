# WHY: Compare measurements from EXECUTE passes 1 and 2; no network execution
# or fitting is performed.
import numpy as np
with np.load("/work/pass_1.npz") as data:
    source = data["source__outputs"]
with np.load("/work/pass_2.npz") as data:
    target = data["answer__outputs"]
difference = np.abs(source-target)
print("Exactly equal:", np.array_equal(source,target))
print("Maximum error per test state:", difference.max(axis=(1,2)))
for sample in range(len(source)):
    print("Test state", sample)
    for j in range(4):
        events = np.flatnonzero(source[sample,:,j] != W["c"][j])
        print(" output",j,"measured non-baseline steps:",events.tolist())
assert np.array_equal(source,target)
