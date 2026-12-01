# WHY: Analyze filter coefficients and downstream weight norms only, to guide a DC-preserving kernel reduction.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
v = z["conv2_w"]
q = np.array([[1,1,1], [1,0,-1], [1,-2,1]], dtype=float)
q /= np.linalg.norm(q,axis=1,keepdims=True)
wc = np.einsum("ac,ocuv->oauv",q,w)
xx = np.arange(-2,3)[None,:]
yy = np.arange(-1,2)[:,None]
importance = np.sqrt(np.sum(v*v,axis=(0,2,3)))
print("filter: RGB-basis energies; luminance DC, dx, dy; conv2 column norm")
for o in range(32):
    print(o, np.round(np.sum(wc[o]**2,axis=(1,2)),3),
          np.round([wc[o,0].sum(),(wc[o,0]*xx).sum(),(wc[o,0]*yy).sum()],3),
          round(importance[o],3))
print("Luminance kernels (orthonormal RGB average):")
for o in range(32):
    print(o, np.array2string(wc[o,0],precision=3,suppress_small=True))
print("RGB kernels for representative chromatic filters:")
for o in [0,10,14,17,25,30]:
    print(o, np.array2string(w[o],precision=3,suppress_small=True))
