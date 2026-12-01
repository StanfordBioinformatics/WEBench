# WHY: Compare EXECUTE measurements for the already-built candidate; no fitting
# or network execution is performed here.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
print("Maximum absolute errors per test:", np.max(np.abs(s-t),axis=(1,2)))
print("Bitwise-identical output arrays:", np.array_equal(s,t))
baseline = np.load("/work/source_copy.npz")["c"]
for i in range(len(s)):
    print("Test",i,"non-baseline output samples:",
          np.count_nonzero(s[i] != baseline,axis=0).tolist())
    print("Measured pulse indices:",
          [np.flatnonzero(s[i,:,j] != baseline[j]).tolist() for j in range(4)])
