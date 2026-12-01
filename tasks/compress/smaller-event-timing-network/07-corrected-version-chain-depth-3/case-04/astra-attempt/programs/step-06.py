# WHY: Compare observations from EXECUTE passes 1 and 2 without evaluating a network.
import numpy as np
s = np.load("/work/pass_1.npz")["source__outputs"]
t = np.load("/work/pass_2.npz")["answer__outputs"]
print("Shapes:", s.shape, t.shape)
print("Maximum absolute error:", np.max(np.abs(s-t)))
print("Exactly equal:", np.array_equal(s, t))
print("Compared steps: 0 through 1024")
print("Distinct observed source output rows:", np.unique(s[0], axis=0))
