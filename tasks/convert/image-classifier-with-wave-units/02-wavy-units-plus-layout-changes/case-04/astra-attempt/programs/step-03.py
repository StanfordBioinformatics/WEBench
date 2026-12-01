# WHY: Derive input-domain interval bounds and inspect channel coupling, using weights only.
import numpy as np
s = np.load("/work/source_arrays.npz")
w1, b1 = s["source_w1"], s["source_b1"]
w2, b2 = s["source_w2"], s["source_b2"]
r1 = np.abs(w1).sum((1,2,3))
lo1, hi1 = b1-r1, b1+r1
upper1 = np.maximum(hi1, 0)
lo2 = b2 + (np.minimum(w2,0)*upper1[None,:,None,None]).sum((1,2,3))
hi2 = b2 + (np.maximum(w2,0)*upper1[None,:,None,None]).sum((1,2,3))
print("domain pre1 bounds:", np.c_[lo1,hi1])
print("domain pre2 bounds:", np.c_[lo2,hi2])
print("w2 spatial sums:\n", w2.sum((2,3)))
print("w2 input-channel absolute sums:", np.abs(w2).sum((0,2,3)))
np.savez("/work/domain_bounds.npz", lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2)
