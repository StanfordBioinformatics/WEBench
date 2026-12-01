# WHY: Find near-proportional weight hyperplanes and compute permitted mean/covariance-based margins.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
S,b,A,c = (np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c'])
X = np.asarray(W['calibration'])
mu = X.mean(axis=0)
cov = np.cov(X, rowvar=False, ddof=0)
B = np.column_stack([S,b])
rn = np.linalg.norm(B,axis=1)
U = B/rn[:,None]
dist = np.sqrt(np.maximum(0, 2-2*np.abs(U@U.T)))
np.fill_diagonal(dist,0)
Z = linkage(squareform(dist,checks=False), method='complete')
for tol in [.001,.003,.01,.02,.05,.1]:
    labs = fcluster(Z,tol,criterion='distance')
    sizes = np.bincount(labs)[1:]
    print("tol",tol,"groups",len(sizes),"size counts",np.unique(sizes,return_counts=True))
labels = fcluster(Z,.02,criterion='distance')
mz = S@mu+b
sz = np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',S,cov,S)))
print("covariance eigenvalues",np.linalg.eigvalsh(cov)[::-1][:25])
for lab in np.unique(labels):
    inds=np.flatnonzero(labels==lab)
    print("group",lab,"units",inds.tolist(),
          "margin",np.round(mz[inds]/sz[inds],3).tolist(),
          "A norms",np.round(np.linalg.norm(A[:,inds],axis=0),3).tolist(),
          "diameter",float(dist[np.ix_(inds,inds)].max()))
np.savez('/work/structure.npz',mean=mu,cov=cov,labels=labels,dist=dist,mz=mz,sz=sz)
