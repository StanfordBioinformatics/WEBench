# WHY: Inspect supplied weights and spatial structure to guide an analytic kernel conversion.
import numpy as np
print(list(W.keys()))
w=np.asarray(W["conv1_w"],dtype=np.float64)
b=np.asarray(W["conv1_b"],dtype=np.float64)
print("shape",w.shape)
print("bias",np.round(b,4))
print("spatial energy",np.round(np.sum(w*w,axis=(0,1)),4))
print("channel spatial sums",np.round(w.sum(axis=(2,3)),4))
print("filter norms",np.round(np.sqrt(np.sum(w*w,axis=(1,2,3))),4))
print("conv2 incoming norms", np.round(np.sqrt(np.sum(W["conv2_w"]**2,axis=(0,2,3))),4))
for i in range(32):
    print("filter",i, "sum across RGB")
    print(np.round(w[i].sum(axis=0),3))
