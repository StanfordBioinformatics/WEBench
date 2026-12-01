# WHY: Compare already-returned EXECUTE outputs for the fixed candidate.
# This does not run a network or alter any weights.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
print("Compared shapes:", s.shape, t.shape)
print("Maximum absolute error:", np.max(np.abs(s-t)))
print("Exactly equal:", np.array_equal(s, t))
baseline = W["c"]
for j in range(4):
    print(f"Output {j}: observed nonbaseline steps",
          np.flatnonzero(s[0, :, j] != baseline[j]).tolist())
