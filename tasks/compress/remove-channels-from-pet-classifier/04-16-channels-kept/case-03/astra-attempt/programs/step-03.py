# WHY: Evaluate low-rank structure of weight-product tensors and a weight-only clustering baseline.
import numpy as np
from scipy.cluster.vq import kmeans2
F=np.load("/work/folded.npz")
A,b,B,c,D=[F[k] for k in ("A","b","B","c","D")]
n=np.linalg.norm(A,axis=1)
Un=A/n[:,None]
L,s,Vh=np.linalg.svd(Un,full_matrices=False)
U=L*s
C=B*n[None,:]
G=U@U.T
# These are Gram matrices of explicit parameter tensors, not activation covariances.
for name,K in [
    ("linear paths",G),
    ("quadratic filter tensor",G**2),
    ("linear plus quadratic",G+0.3*G**2),
    ("constant plus linear plus quadratic",0.5+G+0.3*G**2),
]:
    eig=np.linalg.eigvalsh(C@K@C.T)[::-1]
    eig=np.maximum(eig,0)
    print(name,"rank energy",[float(eig[:k].sum()/eig.sum()) for k in (8,12,16,24,32)])
# Deterministic spherical clustering, scored exclusively by distances between filters.
rng=np.random.default_rng(2026)
importance=np.linalg.norm(C,axis=0)**2
best=None
for start in range(32):
    chosen=[int(rng.choice(128,p=importance/importance.sum()))]
    for j in range(1,16):
        ds=np.maximum(0,1-(U@U[chosen].T).max(axis=1))
        pp=importance*ds
        chosen.append(int(rng.choice(128,p=pp/pp.sum())))
    centers=U[chosen].copy()
    for it in range(100):
        assignment=np.argmax(U@centers.T,axis=1)
        old=centers.copy()
        for j in range(16):
            ids=np.flatnonzero(assignment==j)
            if len(ids):
                centers[j]=(importance[ids,None]*U[ids]).sum(axis=0)
                centers[j]/=np.linalg.norm(centers[j])
        if np.max(np.abs(centers-old))<1e-10:
            break
    loss=float(np.sum(importance*(1-(U@centers.T).max(axis=1))))
    if best is None or loss<best[0]:
        best=(loss,centers.copy(),assignment.copy())
loss,centers,assignment=best
print("clustering weight loss",loss,"cluster sizes",np.bincount(assignment,minlength=16))
print("cosines to cluster representative",np.quantile((U@centers.T).max(axis=1),[0,.1,.25,.5,.75,.9,1]))
# Fit only the explicit parameter tensors to representative directions.
poly=lambda x: 0.5+x+0.3*x*x
Kcc=poly(centers@centers.T)
O=np.linalg.solve(Kcc+1e-8*np.eye(16),(C@poly(U@centers.T)).T).T
for degree in (0,1,2):
    Gs=G**degree
    Gc=(centers@centers.T)**degree
    Gx=(U@centers.T)**degree
    target=float(np.sum((C.T@C)*Gs))
    residual=target+float(np.sum((O.T@O)*Gc))-2*float(np.sum((C.T@O)*Gx))
    print("parameter tensor degree",degree,"relative squared residual",residual/target)
np.savez("/work/tensor_setup.npz",U=U,C=C,Vh=Vh,n=n,centers=centers,assignment=assignment)
print("BN6 gamma / filter norm",np.quantile(W["bn6_gamma"]/n,[0,.1,.25,.5,.75,.9,1]))
print("BN6 beta / filter norm",np.quantile(W["bn6_beta"]/n,[0,.1,.25,.5,.75,.9,1]))
