# WHY: Compare EXECUTE measurements only; no network execution or fitting.
import numpy as np
source = np.load("/work/pass_3.npz")["source__outputs"]
target = np.load("/work/pass_4.npz")["answer__outputs"]
print("Exact equality:", np.array_equal(source, target))
print("Maximum absolute error per output:",
      np.max(np.abs(source-target), axis=(0,1)))
for k in range(3):
    for j in (0,3):
        events = np.flatnonzero(source[k,:,j] != W["c"][j])
        print("Probe", k, "output", j, "observed event indices:",
              events.tolist())
