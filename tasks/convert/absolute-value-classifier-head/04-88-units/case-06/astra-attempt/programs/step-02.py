# WHY: Identify weight redundancy and compute affine means/variances from permitted feature summaries, without evaluating individual inputs.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=np.load('/work/source_arrays.npz')
W0,b,A=S['src_W'],S['src_b'],S['src_A']
X=S['calibration']
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez('/work/moments.npz',mu=mu,cov=cov)
B=np.c_[W0,b]
n=np.linalg.norm(B,axis=1); U=B/n[:,None]
G=U@U.T
nc, lab=connected_components(np.abs(G)>.999, directed=False)
am=W0@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',W0,cov,W0))
print("components",nc,"sizes",np.bincount(lab))
print(" idx b nB |A| |A|*nB affine_mean affine_sd mean/sd closest cosine A_cosine")
for i in range(128):
    g=G[i].copy();g[i]=0;j=np.argmax(abs(g))
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    print(f"{i:3d} {b[i]:9.4f} {n[i]:7.4f} {np.linalg.norm(A[:,i]):7.4f} {np.linalg.norm(A[:,i])*n[i]:8.4f} {am[i]:9.4f} {sd[i]:7.4f} {am[i]/sd[i]:8.3f} {j:3d} {g[j]: .7f} {ac: .5f}")
print("clusters with multiple rows")
for k in range(nc):
    ids=np.where(lab==k)[0]
    if len(ids)>1:
        signs=np.sign(G[ids[0],ids])
        coeff=A[:,ids]*n[ids]
        print(ids, "signs",signs,"sum coeff norm",np.linalg.norm(coeff.sum(axis=1)),
              "sum individual coeff norms",np.linalg.norm(coeff,axis=0).sum())
np.save('/work/labels.npy',lab)
