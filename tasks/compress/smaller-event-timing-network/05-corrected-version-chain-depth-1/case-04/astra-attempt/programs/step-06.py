# WHY: Compare outputs already measured by EXECUTE; no network is run or fitted.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"]

print("Maximum absolute error:", np.max(np.abs(source-target)))
print("Exactly equal:", np.array_equal(source, target))
print("Maximum error by initial count:",
      np.max(np.abs(source-target), axis=(1,2)))
print("Measured first-output values:", np.unique(source[:,:,0]))
for m in range(source.shape[0]):
    events = [np.flatnonzero(source[m,:,j] != source[m,0,j]).tolist()
              for j in range(4)]
    print("Initial count", m, "measured pulse steps by output:", events)
