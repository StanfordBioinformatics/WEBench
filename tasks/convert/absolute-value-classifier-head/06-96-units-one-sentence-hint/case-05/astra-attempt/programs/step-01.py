# WHY: Inspect only weights, box-wide bounds, and supplied-data summary statistics to identify an algebraic compression.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("arrays", list(W.keys()))
S=np.asarray(W['src_W']); b=np.asarray(W['src_b'])
A=np.asarray(W['src_A']); c=np.asarray(W['src_c'])
lo=np.asarray(W['box_lo']); hi=np.asarray(W['box_hi'])
X=np.asarray(W['calibration'])
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W.keys()})
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False)
np.savez('/work/summaries.npz',mu=mu,cov=cov)
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box ranges",lo.min(),lo.max(),hi.min(),hi.max())
print("row norm percentiles",np.percentile(np.linalg.norm(S,axis=1),[0,10,25,50,75,90,100]))
print("output column norm percentiles",np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print("bias percentiles",np.percentile(b,[0,10,25,50,75,90,100]))
print("box-stable positive", np.flatnonzero(lb>=0))
print("box-stable negative", np.flatnonzero(ub<=0))
T=np.column_stack([S,b]); norms=np.linalg.norm(T,axis=1); R=T/norms[:,None]
corr=np.abs(R@R.T); np.fill_diagonal(corr,0)
print("closest absolute row correlations",np.percentile(corr.max(axis=1),[0,10,25,50,75,90,100]))
print("W singular values",np.linalg.svd(S,compute_uv=False))
pairs=[(float(corr[i,j]),i,j) for i in range(128) for j in range(i) if corr[i,j]>0.99]
print("pairs >.99", sorted(pairs,reverse=True))
print("cov eig percentiles",np.percentile(np.linalg.eigvalsh(cov),[0,10,25,50,75,90,100]))
