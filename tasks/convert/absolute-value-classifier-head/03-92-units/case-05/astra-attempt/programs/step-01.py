# WHY: Inspect supplied weights, affine-row similarities, and domain bounds without evaluating a network.
import numpy as np, os
from scipy.spatial.distance import pdist, squareform
print(type(W))
print(list(W.keys()))
a={k:np.asarray(W[k],dtype=np.float64) for k in W.keys()}
np.savez('/work/source_arrays.npz',**a)
w,b,A,c,lo,hi=[a[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
r=np.column_stack((w,b))
nr=np.linalg.norm(r,axis=1)
u=r/nr[:,None]
cos=u@u.T
np.fill_diagonal(cos,0)
mins=b+np.sum(np.where(w>=0,w*lo,w*hi),axis=1)
maxs=b+np.sum(np.where(w>=0,w*hi,w*lo),axis=1)
print('weight norms',np.min(nr),np.median(nr),np.max(nr))
print('A norms',np.min(np.linalg.norm(A,axis=0)),np.median(np.linalg.norm(A,axis=0)),np.max(np.linalg.norm(A,axis=0)))
print('box ranges',np.min(lo),np.max(lo),np.min(hi),np.max(hi))
print('always active',np.where(mins>=0)[0].tolist(),'always inactive',np.where(maxs<=0)[0].tolist())
print('nearest absolute direction distances quantiles',np.quantile(np.sqrt(np.maximum(0,2-2*np.max(np.abs(cos),axis=1))),[0,.1,.25,.5,.75,.9,1]))
print('nearest rows: i j signed cosine, scaled output norm')
for i in range(128):
    j=np.argmax(np.abs(cos[i]))
    print(i,j,round(cos[i,j],7),round(nr[i]*np.linalg.norm(A[:,i]),5))
