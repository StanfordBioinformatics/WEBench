# WHY: Inspect weight structure and global box bounds without evaluating any input.
import numpy as np
from scipy.spatial.distance import pdist, squareform
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
S=np.asarray(W['src_W']); b=np.asarray(W['src_b'])
A=np.asarray(W['src_A']); c=np.asarray(W['src_c'])
lo=np.asarray(W['box_lo']); hi=np.asarray(W['box_hi'])
cal=np.asarray(W['calibration'])
np.savez('/work/source_arrays.npz',S=S,b=b,A=A,c=c,lo=lo,hi=hi,cal=cal)
for name,x in [('W',S),('b',b),('A',A),('c',c),('lo',lo),('hi',hi)]:
    print(name,x.shape,'min/max',x.min(),x.max(),'norm',np.linalg.norm(x))
print('W row norms', np.quantile(np.linalg.norm(S,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('A col norms', np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print('W singular values',np.linalg.svd(S,compute_uv=False))
print('A singular values',np.linalg.svd(A,compute_uv=False))
Z=np.column_stack([S,b])
norms=np.linalg.norm(Z,axis=1)
Zn=Z/norms[:,None]
sim=Zn@Zn.T
np.fill_diagonal(sim,0)
pairs=sorted([(abs(sim[i,j]),sim[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print('Top row similarities',pairs[:75])
lb=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
ub=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print('Stable positive',np.flatnonzero(lb>=0),'negative',np.flatnonzero(ub<=0))
print('interval width range',np.quantile(ub-lb,[0,.25,.5,.75,1]))
print('calibration mean range',cal.mean(axis=0).min(),cal.mean(axis=0).max())
print('calibration covariance eigenvalues',np.linalg.eigvalsh(np.cov(cal,rowvar=False))[::-1])
