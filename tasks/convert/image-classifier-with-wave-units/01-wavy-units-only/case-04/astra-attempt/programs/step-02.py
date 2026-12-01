# WHY: Compute weight-only interval bounds and inspect readout sensitivity to guide an analytic activation construction.
import numpy as np
S=np.load("/work/source_packet.npz")
w1,b1,w2,b2,head=[S[k] for k in ["source_w1","source_b1","source_w2","source_b2","source_head"]]
s1=np.abs(w1).sum(axis=(1,2,3))
lo1=b1-s1
hi1=b1+s1
pmax=np.maximum(hi1,0)
lo2=b2+(np.minimum(w2,0)*pmax[None,:,None,None]).sum(axis=(1,2,3))
hi2=b2+(np.maximum(w2,0)*pmax[None,:,None,None]).sum(axis=(1,2,3))
print("Layer 1 guaranteed intervals:\n",np.c_[lo1,hi1])
print("Layer 2 conservative intervals:\n",np.c_[lo2,hi2])
print("Calibration / domain maximum ratio layer1:", S["probe_abs_pre1"]/np.maximum(-lo1,hi1))
print("Head:\n", head)
print("Layer2 abs input-channel weight sums:\n", np.abs(w2).sum(axis=(2,3)))
np.savez("/work/domain_bounds.npz",lo1=lo1,hi1=hi1,lo2=lo2,hi2=hi2)
