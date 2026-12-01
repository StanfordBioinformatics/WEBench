# WHY: Measure weight-only colour/spatial structure and downstream channel norms.
import numpy as np
from scipy.fft import dctn
w = np.asarray(W["conv1_w"], dtype=np.float64)
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
q /= np.linalg.norm(q,axis=1,keepdims=True)
v = np.einsum("ac,ocuv->oauv",q,w)
d = dctn(v, axes=(-2,-1), norm="ortho")
n2 = np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3)))
print("Colour-mode total squared norms:",np.sum(v*v,axis=(0,2,3)))
print("Colour-mode horizontal DCT energies:\n",np.sum(d*d,axis=(0,2)))
print("Colour-mode DC squared norms:",np.sum(d[:,:,0,0]**2,axis=0))
print("conv2 input-channel norms:",np.round(n2,3))
print("Per filter: DC RGB sums; luminance norm; chromatic norm")
for o in range(32):
    print(o, np.round(w[o].sum(axis=(1,2)),3),
          round(np.linalg.norm(v[o,0]),3),round(np.linalg.norm(v[o,1:]),3))
