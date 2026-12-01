# WHY: Compute weight-only interval bounds and sensitivity summaries, without evaluating any input.
import numpy as np
S = np.load("/work/source_arrays.npz")
w1, b1 = S["source_w1"], S["source_b1"]
w2, b2 = S["source_w2"], S["source_b2"]
r1 = np.abs(w1).sum(axis=(1,2,3))
lo1, hi1 = b1-r1, b1+r1
u1 = np.maximum(hi1,0)
lo2 = b2 + np.sum(np.minimum(w2,0)*u1[None,:,None,None],axis=(1,2,3))
hi2 = b2 + np.sum(np.maximum(w2,0)*u1[None,:,None,None],axis=(1,2,3))
print("Layer 1 domain lower:", lo1)
print("Layer 1 domain upper:", hi1)
print("Layer 1 calibration absolute:", S["probe_abs_pre1"])
print("Layer 2 interval lower:", lo2)
print("Layer 2 interval upper:", hi2)
print("Layer 2 calibration absolute:", S["probe_abs_pre2"])
print("Layer 2 row L1:", np.abs(w2).sum(axis=(1,2,3)))
print("Layer 2 signed channel sums:\n",w2.sum(axis=(2,3)))
print("Readout:\n",S["source_head"])
