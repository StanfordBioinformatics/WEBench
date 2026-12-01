# WHY: Compare outputs returned by EXECUTE; this does not run either network.
import numpy as np
a = np.load('/work/pass_1.npz')['source__outputs']
b = np.load('/work/pass_2.npz')['answer__outputs']
err = np.abs(a-b)
print("Maximum absolute error per starting state:", err.max(axis=(1,2)))
print("Exactly equal:", np.array_equal(a,b))
for i in range(len(a)):
    print("State", i, "observed values by output:",
          [np.unique(a[i,:,j]).tolist() for j in range(4)])
if np.any(err):
    idx = np.argwhere(err != 0)
    print("First discrepancies:", idx[:20].tolist())
