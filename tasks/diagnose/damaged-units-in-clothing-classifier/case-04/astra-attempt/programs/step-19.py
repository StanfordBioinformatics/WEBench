# WHY: Construct a weight-only covariance-completion repair, retaining orthogonal spatial information.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import orthogonal_procrustes
from pathlib import Path
z=np.load("/work/source_weights.npz")
A=z["W1"];b=z["b1"];B=z["W2"];C=z["W3"]-z["W3"].mean(axis=0,keepdims=True)
bad=np.array([0,5,6]);good=np.array([1,2,3,4,7,8,9,10,11])
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
F=(C@(np.maximum(B,0)+2*np.minimum(B,0))).T
F/=np.linalg.norm(F,axis=1,keepdims=True)
K=F@F.T
saved={}
for sig in [0,1,2]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A.copy()
    X-=X.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(X,axis=1)
    Xn=X/norms[:,None];G=Xn@Xn.T
    ii,jj=np.triu_indices(9,1)
    kg=K[np.ix_(good,good)][ii,jj];gg=G[np.ix_(good,good)][ii,jj]
    slope,offset=np.linalg.lstsq(np.stack([kg,np.ones_like(kg)],axis=1),gg,rcond=None)[0]
    Ggg=G[np.ix_(good,good)]
    inv=np.linalg.inv(Ggg)
    target=slope*K+offset
    np.fill_diagonal(target,1.)
    coeff=target[np.ix_(bad,good)]@inv
    residual_cov=target[np.ix_(bad,bad)]-coeff@Ggg@coeff.T
    eig,U=np.linalg.eigh(residual_cov)
    print("sigma",sig,"slope/offset",slope,offset,"residual eigenvalues",eig)
    if eig.min()<=0:
        residual_cov+=np.eye(3)*(1e-5-eig.min())
        eig,U=np.linalg.eigh(residual_cov)
    R=Xn[bad]-G[np.ix_(bad,good)]@inv@Xn[good]
    eR,UR=np.linalg.eigh(R@R.T)
    invrootR=(UR*(1/np.sqrt(np.maximum(eR,1e-10))))@UR.T
    basis=invrootR@R
    rootM=(U*np.sqrt(eig))@U.T
    O,_=orthogonal_procrustes(rootM, R@basis.T)
    T=rootM@O@invrootR
    co0=G[np.ix_(bad,good)]@inv
    scale=np.median(norms[good])
    coeff_good=(coeff-T@co0)/norms[good][None,:]*scale
    coeff_bad=T/norms[bad][None,:]*scale
    newA=coeff_good@A[good]+coeff_bad@A[bad]
    newb=coeff_good@b[good]+coeff_bad@b[bad]
    Ar=A.copy();br=b.copy();Ar[bad]=newA;br[bad]=newb
    name=f"/work/gram_sigma{sig}.npz"
    np.savez(name,corrupt_mask=mask,W1=Ar,b1=br)
    saved[str(sig)]=dict(coeff_good=coeff_good,coeff_bad=coeff_bad,slope=slope,offset=offset)
    print("good coefficients\n",np.round(coeff_good,3))
    print("donor coefficients\n",np.round(coeff_bad,3))
    print("norms",np.linalg.norm(newA,axis=1),"means",newA.mean(axis=1),"bias",newb)
    print("cosines to donor",np.sum(newA*A[bad],axis=1)/np.linalg.norm(newA,axis=1)/np.linalg.norm(A[bad],axis=1))
import pickle
with open("/work/gram_repair_design.pkl","wb") as f:pickle.dump(saved,f)
print("Current provisional answer norms",np.linalg.norm(np.load("/work/answer.npz")["W1"][bad],axis=1))
