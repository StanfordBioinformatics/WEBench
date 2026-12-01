# WHY: Compare already-returned EXECUTE outputs; no network is run or fitted.
import numpy as np
source = np.load("/work/pass_1.npz")["source__outputs"]
target = np.load("/work/pass_2.npz")["answer__outputs"]
print("Exact equality:", np.array_equal(source, target))
print("Maximum absolute error per output:",
      np.max(np.abs(source-target), axis=(0,1)))
baseline = W["c"]
for j in range(4):
    events = np.flatnonzero(source[0,:,j] != baseline[j])
    print("Output", j, "event count:", len(events),
          "first observed event indices:", events[:12].tolist())
