# WHY: Compare only EXECUTE-returned outputs, without running either network
# or changing the analytically constructed weights.
import numpy as np
sfile = np.load("/work/pass_1.npz")
tfile = np.load("/work/pass_2.npz")
print("Pass 1 keys:", sfile.files)
print("Pass 2 keys:", tfile.files)
source = sfile["source__outputs"][0]
target = tfile["answer__outputs"][0]
n = (len(source)-1)//3 + 1
err = np.abs(target[:n] - source[0:3*n:3])
print("Compared target steps:", n)
print("Maximum absolute error:", float(err.max()))
print("Mismatch count:", int(np.count_nonzero(err > 1e-6)))
for name, values in [("source", source), ("target", target)]:
    print(name, "nonbaseline steps per output:",
          [np.flatnonzero(values[:,j] != values[0,j]).tolist()
           for j in range(4)])
