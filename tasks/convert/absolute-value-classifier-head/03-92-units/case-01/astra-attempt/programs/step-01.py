# WHY: Inspect weight geometry and exact box bounds, without evaluating any network on individual inputs.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
if hasattr(W, 'keys'):
    print(list(W.keys()))
D={k:np.asarray(W[k],dtype=np.float64) for k in
   ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']}
np.savez('/work/source_arrays.npz',**D)
B,b,A,c,lo,hi,X=[D[k] for k in
   ['src_W','src_b','src_A','src_c','box_lo','box_hi','calibration']]
print('shapes:', [(k,v.shape) for k,v in D.items()])
print('weight norm ranges:', np.min(np.linalg.norm(B,axis=1)),np.max(np.linalg.norm(B,axis=1)),
      np.min(np.linalg.norm(A,axis=0)),np.max(np.linalg.norm(A,axis=0)))
lower=np.maximum(B,0)@lo+np.minimum(B,0)@hi+b
upper=np.maximum(B,0)@hi+np.minimum(B,0)@lo+b
print('box-stable positive:',np.flatnonzero(lower>=0))
print('box-stable negative:',np.flatnonzero(upper<=0))
print('bounds per unit:',np.round(np.stack([lower,upper],axis=1),3))
P=np.column_stack([B,b])
norm=np.linalg.norm(P,axis=1)
U=P/norm[:,None]
cos=U@U.T
np.fill_diagonal(cos,0)
inds=np.argsort(-np.abs(cos).max(axis=1))
print('nearest abs row cosines:')
for i in inds:
    j=np.argmax(np.abs(cos[i]))
    print(int(i),int(j),round(float(cos[i,j]),8),
          round(float(norm[i]),5),round(float(np.linalg.norm(A[:,i])*norm[i]),5))
print('A singular values:',np.linalg.svd(A,compute_uv=False))
print('affine singular values:',np.linalg.svd(A@B,compute_uv=False))
print('box ranges:',lo.min(),lo.max(),hi.min(),hi.max())
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez('/work/moments.npz',mean=mu,cov=cov)
print('mean range:',mu.min(),mu.max(),'covariance eigenvalue range:',
      np.linalg.eigvalsh(cov)[[0,-1]])
