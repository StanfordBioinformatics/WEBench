# WHY: Analyze kernel bases and weight products only, to guide an analytic compression.
import numpy as np
from scipy.fft import dct
z = np.load("/work/source_weights.npz")
w, b, v = z["conv1_w"], z["conv1_b"], z["conv2_w"]
np.set_printoptions(precision=3, suppress=True, linewidth=160)

C = np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
C /= np.linalg.norm(C,axis=1,keepdims=True)
wc = np.einsum("ac,ocuv->oauv", C, w)
wd = dct(dct(wc,axis=2,norm="ortho"),axis=3,norm="ortho")
print("DCT energy, luminance:")
print(np.sum(wd[:,0]**2,axis=0))
print("DCT energy, chrominance:")
print(np.sum(wd[:,1:]**2,axis=(0,1)))
print("o: total norm, luminance fraction, vertical-odd fraction, horizontal-odd fraction, conv2 channel norm")
for o in range(32):
    e = np.sum(wd[o]**2)
    print(o, round(np.sqrt(e),3),
          round(np.sum(wd[o,0]**2)/e,3),
          round(np.sum(wd[o,:,1]**2)/e,3),
          round(np.sum(wd[o,:,:,1::2]**2)/e,3),
          round(np.linalg.norm(v[:,o]),3))
print("Spatial energy in conv2:")
print(np.mean(v*v,axis=(0,1)))
print("conv2 DC singular values:")
print(np.linalg.svd(v.sum(axis=(2,3)),compute_uv=False))
print("conv1 high-norm color kernels:")
for o in [1,7,8,23]:
    print("channel",o)
    print(wc[o])
