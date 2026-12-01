# WHY: Compute input-domain bounds and weight sensitivities; no inputs or activations are evaluated.
import numpy as np
s = np.load("/work/supplied.npz")
w1,b1,w2,b2 = [s[k] for k in ("source_w1","source_b1","source_w2","source_b2")]
r1 = np.sum(np.abs(w1), axis=(1,2,3))
lo1, hi1 = b1-r1, b1+r1
print("layer1 lower:", lo1)
print("layer1 upper:", hi1)
print("empirical abs1:", s["probe_abs_pre1"])
# Including zero accommodates convolution padding.
lo_h1 = np.minimum(np.maximum(lo1,0),0)
hi_h1 = np.maximum(hi1,0)
lo2 = b2 + (np.maximum(w2,0)*lo_h1[None,:,None,None]
            + np.minimum(w2,0)*hi_h1[None,:,None,None]).sum((1,2,3))
hi2 = b2 + (np.maximum(w2,0)*hi_h1[None,:,None,None]
            + np.minimum(w2,0)*lo_h1[None,:,None,None]).sum((1,2,3))
print("layer2 conservative lower:",lo2)
print("layer2 conservative upper:",hi2)
print("empirical abs2:", s["probe_abs_pre2"])
print("conv2 sums over space by input/output channel:\n",w2.sum((2,3)))
print("conv2 abs sums by input/output channel:\n",np.abs(w2).sum((2,3)))
