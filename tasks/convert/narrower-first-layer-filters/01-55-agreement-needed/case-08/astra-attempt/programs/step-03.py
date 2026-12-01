# WHY: Inspect filter structure and downstream coefficient sensitivity, using weights only.
import numpy as np
z = np.load("/work/source_weights.npz")
w, b, v = z["conv1_w"], z["conv1_b"], z["conv2_w"]
dc = w.sum(axis=(2,3))
lum = w.sum(axis=1)
sensitivity = np.sqrt(np.sum(v*v,axis=(0,2,3)))
print("conv2 input-channel coefficient norms:",np.round(sensitivity,3))
for o in range(32):
    print("FILTER",o,"bias",round(float(b[o]),3),
          "RGB DC",np.round(dc[o],3),"next-norm",round(float(sensitivity[o]),3))
    print(np.round(lum[o],3))
# These are coefficient cosine similarities, not activation correlations.
A = w.reshape(32,-1)
A = A / np.linalg.norm(A,axis=1,keepdims=True)
cos = A @ A.T
pairs = sorted([(cos[i,j],i,j) for i in range(32) for j in range(i)])
print("Most negative coefficient cosines:",pairs[:10])
print("Most positive coefficient cosines:",pairs[-10:])
