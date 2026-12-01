# WHY: Compare already-executed outputs only; do not run a network or fit weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"][0]
difference = target[:513] - source[::2]
print("Compared target steps 0 through 512.")
print("Maximum absolute error:", np.max(np.abs(difference)))
print("Exact equality:", np.array_equal(target[:513], source[::2]))
print("Per-output nonbaseline counts in compared source window:",
      np.count_nonzero(source[::2] != np.asarray(W["c"]), axis=0))
