# WHY: Find possible duplicated/signed hidden units using weight signatures only.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster
D=np.load('/work/sources.npz')
feat=[]; orig=[]
for p in ['A','B']:
    wi=D[p+'_W_ih'].reshape(3,64,8)
    bi=D[p+'_b_ih'].reshape(3,64)
    bh=D[p+'_b_hh'].reshape(3,64)
    f=np.concatenate([wi[0],wi[1],(bi[0]+bh[0])[:,None],
                      (bi[1]+bh[1])[:,None],wi[2],bi[2,:,None],bh[2,:,None]],axis=1)
    feat.append(f)
    orig += [(p,i) for i in range(64)]
f=np.concatenate(feat)
sign=np.ones(f.shape[1]); sign[18:]=-1
dist=np.minimum(cdist(f,f),cdist(f,f*sign))
np.fill_diagonal(dist,np.inf)
for p,sl in [('A',slice(0,64)),('B',slice(64,128))]:
    print(p, "nearest signature distances",np.round(np.sort(dist[sl].min(axis=1)),6))
print("closest pairs")
for ix in np.argsort(dist.ravel())[:80:2]:
    i,j=np.unravel_index(ix,dist.shape)
    s=1 if np.linalg.norm(f[i]-f[j]) < np.linalg.norm(f[i]-f[j]*sign) else -1
    print(orig[i],orig[j],"sign",s,"dist",round(dist[i,j],7))
for p in ['A','B']:
    print('\n',p,'input and bias signatures by unit')
    wi=D[p+'_W_ih'].reshape(3,64,8)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    for i in range(64):
        print(i, 'in norms',np.round(np.linalg.norm(wi[:,i,:],axis=1),4),
              'bsum',np.round(bi[:,i]+bh[:,i],4),
              'n_bias',np.round([bi[2,i],bh[2,i]],4),
              'Vnorm',round(np.linalg.norm(D[p+'_V'][:,i]),3))
np.savez('/work/signatures.npz',f=f,sign=sign,dist=dist)
