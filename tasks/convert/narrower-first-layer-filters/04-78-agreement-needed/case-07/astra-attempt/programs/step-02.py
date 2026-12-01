# WHY: Measure kernel structure and downstream weight magnitudes, using weights only.
import numpy as np
from scipy.fft import dctn
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]], dtype=float)
q /= np.linalg.norm(q, axis=1, keepdims=True)
wc = np.einsum("ac,ochw->oahw", q, w)
d = dctn(wc, axes=(-2,-1), norm="ortho")
print("Colour-mode energies (luminance, two opponents):",
      np.sum(wc*wc, axis=(0,2,3)))
print("DCT spatial energy by colour mode:")
print(np.round(np.sum(d*d, axis=0), 4))
print("Filter: colour energies, DC colour coordinates, conv2 input-channel norm")
for i in range(32):
    print(i, np.round(np.sum(wc[i]**2, axis=(1,2)),3),
          np.round(wc[i].sum(axis=(1,2)),3),
          round(float(np.linalg.norm(z["conv2_w"][:,i])),3))
print("conv1 adjacent spatial weight correlations:")
for dx,dy in [(1,0),(2,0),(0,1),(0,2)]:
    a=wc[:,:,:3-dy,:5-dx].reshape(32,3,-1)
    b=wc[:,:,dy:,dx:].reshape(32,3,-1)
    print((dx,dy), np.sum(a*b,axis=(0,2)) /
          np.sqrt(np.sum(a*a,axis=(0,2))*np.sum(b*b,axis=(0,2))))
