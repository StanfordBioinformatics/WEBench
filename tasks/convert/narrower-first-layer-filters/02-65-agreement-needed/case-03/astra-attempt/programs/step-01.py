# WHY: Inspect supplied weights and spatial structure without evaluating the network.
import numpy as np
print("arrays:", list(W.keys()))
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
print("conv1 shape",w.shape,"bias",b)
print("column energy",np.sum(w*w,axis=(0,1,2)))
print("row energy",np.sum(w*w,axis=(0,1,3)))
print("channel energy",np.sum(w*w,axis=(0,2,3)))
print("per-filter norms",np.sqrt(np.sum(w*w,axis=(1,2,3))))
print("per-filter DC",w.sum(axis=(1,2,3)))
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for o in range(32):
    print("filter",o,"bias",b[o],"luminance(sum RGB):")
    print(w[o].sum(axis=0))
    print("RGB spatial sums:",w[o].sum(axis=(1,2)))
print("conv2 input-channel norm",np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3))))
