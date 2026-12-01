# WHY: Inspect supplied weights and spatial structure without running the network.
import numpy as np
print("Names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 biases:", np.round(b, 5))
print("Energy by column:", np.sum(w*w, axis=(0,1,2)))
print("Energy by row:", np.sum(w*w, axis=(0,1,3)))
print("Per-channel norms:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("DC colour sums:\n", np.round(w.sum(axis=(2,3)),4))
print("Mean absolute weights by column:", np.mean(abs(w),axis=(0,1,2)))
for o in range(32):
    print("Filter",o,"RGB-summed spatial kernel:\n",np.round(w[o].sum(axis=0),3))
print("conv2 input channel norms:", np.round(np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3))),3))
