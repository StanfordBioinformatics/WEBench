# WHY: Measure weight-only channel importance and spectral energies to guide an analytic kernel projection.
import numpy as np
from scipy.spatial.distance import cdist
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
v = D["conv2_w"]
down = np.sqrt(np.sum(v*v,axis=(0,2,3)))
print("filter: conv1 norm, conv2 incoming norm, conv2 DC norm")
for o in range(32):
    print(o, round(np.linalg.norm(w[o]),4), round(down[o],4),
          round(np.linalg.norm(v[:,o].sum(axis=(1,2))),4))
xy = np.array([(r,c) for r in range(-1,2) for c in range(-2,3)])
dist = cdist(xy,xy)
for rho in [0.7, 0.85, 0.95]:
    K = rho**dist
    lum = w.sum(axis=1)/np.sqrt(3)
    chrom = w - w.mean(axis=1,keepdims=True)
    le = np.einsum('oi,ij,oj->o',lum.reshape(32,15),K,lum.reshape(32,15))
    ce = np.einsum('oci,ij,ocj->o',chrom.reshape(32,3,15),K,chrom.reshape(32,3,15))
    print("rho =",rho,"luminance energy",np.round(le,3))
    print("rho =",rho,"chrominance energy",np.round(ce,3))
print("other-layer norms:")
for k in D.files:
    if k != "conv1_w":
        a=D[k]
        print(k, "norm",round(np.linalg.norm(a),4),"min/max",round(a.min(),4),round(a.max(),4))
