# WHY: Inspect spatial weight structure and biases to guide an analytic 3x5-to-3x3 transformation.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=150)
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("Arrays:", {k: np.asarray(v).shape for k,v in W.items()})
print("Spatial squared-weight sums:\n", np.sum(w*w, axis=(0,1)))
print("Column squared-weight sums:", np.sum(w*w, axis=(0,1,2)))
print("Biases:", b)
print("Per-filter [norm, outer energy fraction, DC norm, horizontal first moment norm]:")
x = np.arange(-2,3)
dc = w.sum(axis=(2,3))
mx = (w*x[None,None,None,:]).sum(axis=(2,3))
energy = np.sum(w*w, axis=(1,2,3))
outer = np.sum(w[:,:,:,[0,4]]**2, axis=(1,2,3))
print(np.column_stack((np.sqrt(energy),outer/energy,np.linalg.norm(dc,axis=1),np.linalg.norm(mx,axis=1))))
for i in range(32):
    print("Filter",i,"channel sums",dc[i],"bias",b[i])
    print(w[i].sum(axis=0))
