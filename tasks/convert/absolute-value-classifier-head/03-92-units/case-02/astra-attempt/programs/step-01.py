# WHY: Inspect only weight tensors, box bounds, and calibration summary statistics.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("Arrays:", [(k, np.shape(W[k])) for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']])
np.savez('/work/source_arrays.npz', **{k: W[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']})
M,b,A,c = (np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c'])
T=np.column_stack([M,b])
s=np.linalg.norm(T,axis=1)
U=T/s[:,None]
G=U@U.T
np.fill_diagonal(G,-np.inf)
print("Weight norms:", np.percentile(s,[0,10,25,50,75,90,100]))
print("Output column norms:", np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print("A singular values:", np.linalg.svd(A,compute_uv=False))
print("A W singular values:", np.linalg.svd(A@M,compute_uv=False))
pairs=[(float(G[i,j]),i,j) for i in range(128) for j in range(i+1,128)]
pairs.sort(reverse=True)
print("Most aligned augmented rows:",pairs[:65])
print("src_c:",c)
print("Box range:",np.min(W['box_lo']),np.max(W['box_hi']))
X=np.asarray(W['calibration'])
np.savez('/work/moments.npz',mean=X.mean(0),cov=np.cov(X,rowvar=False,bias=True))
