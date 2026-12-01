# WHY: Compare saved EXECUTE results and inspect test coverage; no network is run.
import numpy as np
a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
print("Saved result keys:", a.files, b.files)
ys = a["source__outputs"]
yt = b["answer__outputs"]
err = np.abs(ys-yt)
print("Maximum absolute error:", err.max())
print("Maximum error per input:", err.max(axis=(1,2)))
print("Exact equality:", np.array_equal(ys,yt))
baseline = np.array([-3.,2.,-2.,1.])
print("Nonbaseline output counts per input:")
print(np.count_nonzero(ys != baseline,axis=1))
print("Distinct measured output values:")
for j in range(4):
    print(j, np.unique(ys[:,:,j]))
assert np.array_equal(ys,yt)
