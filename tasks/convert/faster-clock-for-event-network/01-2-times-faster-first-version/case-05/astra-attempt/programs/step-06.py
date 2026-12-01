# WHY: Compare EXECUTE measurements from passes 1 and 2; no network is run or fitted.
import numpy as np
with np.load("/work/pass_1.npz") as z:
    print("Pass 1 keys:", z.files)
    source = z["source__outputs"][0]
with np.load("/work/pass_2.npz") as z:
    print("Pass 2 keys:", z.files)
    target = z["answer__outputs"][0]
delta = target[:513] - source[::2]
print("Compared target steps 0..512 with source steps 0,2,..1024.")
print("Maximum absolute error by output:", np.max(np.abs(delta), axis=0))
print("Mismatching entries:", np.count_nonzero(np.abs(delta) > 1e-6))
print("Candidate output-change steps within the measured segment:",
      np.flatnonzero(np.any(target[1:] != target[:-1], axis=1)) + 1)
