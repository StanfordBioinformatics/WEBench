# WHY: Inspect supplied weights, weight-only similarities, and exact box bounds; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
a={k:np.asarray(W[k]) for k in W.keys()}
np.savez('/work/source_arrays.npz',**a)
for k,v in a.items():
    print(k, v.shape, v.dtype, "range",float(v.min()),float(v.max()),"norm",float(np.linalg.norm(v)))
B=np.c_[a['src_W'],a['src_b']]
norm=np.linalg.norm(B,axis=1)
U=B/norm[:,None]
G=U@U.T
np.fill_diagonal(G,0)
print("row norms",np.round(np.sort(norm),5))
print("nearest absolute cosine",np.round(np.sort(np.max(np.abs(G),axis=1)),7))
lo,hi=a['box_lo'],a['box_hi']
mid=(lo+hi)/2; rad=(hi-lo)/2
zmid=a['src_W']@mid+a['src_b']
zr=np.abs(a['src_W'])@rad
print("box stable plus",np.flatnonzero(zmid-zr>=0))
print("box stable minus",np.flatnonzero(zmid+zr<=0))
print("A singular values",np.linalg.svd(a['src_A'],compute_uv=False))
print("AW singular values",np.linalg.svd(a['src_A']@a['src_W'],compute_uv=False))
print("c",a['src_c'])
PY
