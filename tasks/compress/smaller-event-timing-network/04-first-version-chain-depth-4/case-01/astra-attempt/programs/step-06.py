# WHY: Compare outputs already returned by EXECUTE; this does not run or fit a network.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
digits = np.load("/work/test_digits.npy")
for i,d in enumerate(digits):
    print("digits", d.tolist(), "max absolute error", np.max(np.abs(s[i]-t[i])),
          "nonconstant-output steps",
          [np.flatnonzero(s[i,:,j] != [-3,0,1,1][j]).tolist() for j in range(4)])
print("Overall maximum absolute error:", np.max(np.abs(s-t)))
print("Exact equality:", np.array_equal(s,t))
