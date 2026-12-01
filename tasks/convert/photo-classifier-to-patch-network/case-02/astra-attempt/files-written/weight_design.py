
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial

def spatial_cov(coords1,coords2,c):
    dist=((coords1[:,None,:]-coords2[None,:,:])**2).sum(2)
    ans=np.zeros((3*len(coords1),3*len(coords2)))
    coef=c["cov_coef"].reshape(len(c["cov_colors"]),-1)
    for color,cs in zip(c["cov_colors"],coef):
        sk=np.zeros_like(dist,dtype=float)
        for ell,alpha in zip(c["cov_lengths"],cs):
            if alpha:
                sk+=alpha*((dist==0) if ell==0 else np.exp(-dist/(2*ell*ell)))
        ans+=np.kron(np.outer(color,color),sk)
    return ans

def rstats(beta,sigma):
    sigma=np.maximum(sigma,1e-10)
    a=beta/sigma
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    d=ndtr(a)
    mean=sigma*phi+beta*d
    var=(sigma*sigma+beta*beta)*d+beta*sigma*phi-mean*mean
    return mean,np.maximum(var,1e-12),d

def rcov(cov,beta,sigma,diag=False):
    sigma=np.maximum(sigma,1e-10)
    rho=np.clip(cov/np.outer(sigma,sigma),-1,1)
    a=beta/sigma
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    ans=np.outer(sigma*ndtr(a),sigma*ndtr(a))*rho
    power=rho.copy()
    for n in range(2,19):
        power=power*rho
        h=sigma*phi*eval_hermitenorm(n-2,-a)
        ans+=np.outer(h,h)*power/factorial(n)
    if diag:
        np.fill_diagonal(ans,rstats(beta,sigma)[1])
    return ans

def merge_rows(X,metric,k,importance=None,iters=60):
    # Positive-ray clustering of affine parameter rows.
    metric=(metric+metric.T)/2
    ev,Q=np.linalg.eigh(metric)
    L=Q*np.sqrt(np.maximum(ev,1e-10))
    Z=X@L
    norm=np.maximum(np.linalg.norm(Z,axis=1),1e-12)
    N=Z/norm[:,None]
    if importance is None: importance=np.ones(len(X))
    imp=np.maximum(importance,1e-6)
    weight=(imp*norm)**2
    # Deterministic, weighted farthest-point initialization.
    ids=[int(np.argmax(weight))]
    best=N@N[ids[0]]
    for j in range(1,k):
        score=weight*(1-np.maximum(best,0)**2)
        score[ids]=-1
        ids.append(int(np.argmax(score)))
        best=np.maximum(best,N@N[ids[-1]])
    centers=N[ids].copy()
    label=np.zeros(len(X),int)
    for it in range(iters):
        sims=N@centers.T
        new=sims.argmax(1)
        if it and np.array_equal(new,label): break
        label=new
        for j in range(k):
            idsj=np.flatnonzero(label==j)
            if len(idsj):
                # An average of positive-aligned directions stays in their cone.
                v=(weight[idsj,None]*N[idsj]).sum(0)
                centers[j]=v/max(np.linalg.norm(v),1e-12)
            else:
                loss=weight*(1-np.maximum(sims.max(1),0)**2)
                ii=int(np.argmax(loss))
                centers[j]=N[ii]
                label[ii]=j
    R=np.zeros((k,X.shape[1]))
    for j in range(k):
        idsj=np.flatnonzero(label==j)
        if len(idsj):
            v=(weight[idsj,None]*X[idsj]/norm[idsj,None]).sum(0)
            v/=max(np.sqrt(v@metric@v),1e-12)
            R[j]=v
    cross=(X@metric)@R.T
    labels=cross.argmax(1) # R has unit metric norm.
    C=np.zeros((len(X),k))
    C[np.arange(len(X)),labels]=np.maximum(cross[np.arange(len(X)),labels],0)
    err=np.sum((imp[:,None]*(Z-C@(R@L)))**2)/np.sum((imp[:,None]*Z)**2)
    return R,C,float(err)
