# WHY: Compare already-returned EXECUTE measurements; do not execute or fit a network.
import numpy as np
a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
print("Pass 1 keys:", a.files)
print("Pass 2 keys:", b.files)
ya = a["source__outputs"]
yb = b["answer__outputs"]
print("Compared steps: 0 through 1024")
print("Maximum absolute error:", np.max(np.abs(ya-yb)))
print("Bitwise equal:", np.array_equal(ya,yb))
print("Per-output maximum absolute errors:", np.max(np.abs(ya-yb),axis=(0,1)))
