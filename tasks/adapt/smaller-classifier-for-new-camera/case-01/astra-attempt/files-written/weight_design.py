
import numpy as np
from scipy.optimize import nnls
from scipy.special import ndtr

def full_weight(s,l):
    w=s[f"conv{l}_w"]
    if l!=4: return w.copy()
    out=np.zeros((96,96,3,3))
    for g in range(4):
        out[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)]
    return out

def boundary_dc(w,n,dilation=1):
    yy=(np.arange(w.shape[2])-w.shape[2]//2)*dilation
    xx=(np.arange(w.shape[3])-w.shape[3]//2)*dilation
    return np.einsum("oihw,h,w->oi",w,1-np.abs(yy)/n,1-np.abs(xx)/n)

def spatial_metric(kh,kw,ell=1.2):
    xy=np.array([(y,x) for y in range(kh) for x in range(kw)])
    dd=((xy[:,None]-xy[None,:])**2).sum(2)
    return .15*np.eye(kh*kw)+.65*np.exp(-dd/(2*ell*ell))+.20*np.ones((kh*kw,kh*kw))

def psqrt(C):
    d,u=np.linalg.eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(d,1e-10)))@u.T

def embedding(w,channel_cov,ell=1.2):
    o,i,h,k=w.shape
    lc=psqrt(channel_cov); ls=psqrt(spatial_metric(h,k,ell))
    return np.einsum("oip,ij,pq->ojq",w.reshape(o,i,-1),lc,ls).reshape(o,-1)

def correlation_metric(gram,scales):
    v=np.sqrt(np.maximum(np.diag(gram),1e-12))
    corr=gram/np.outer(v,v)
    return (.5*corr+.5*np.eye(len(v)))*np.outer(scales,scales)

def resize_kernel(w,kh,kw):
    def matrix(old,new):
        if old==new: return np.eye(old)
        p=np.linspace(0,new-1,old)
        a=np.zeros((old,new))
        for j,x in enumerate(p):
            lo=int(np.floor(x)); hi=min(lo+1,new-1)
            if lo==hi: a[j,lo]=1
            else:
                a[j,lo]=hi-x; a[j,hi]=x-lo
        return a
    return np.einsum("oihw,hH,wW->oiHW",w,matrix(w.shape[2],kh),matrix(w.shape[3],kw))

def importance(local,global_):
    a=np.asarray(local); b=np.asarray(global_)
    a=a/max(np.sqrt(np.mean(a*a)),1e-12)
    b=b/max(np.sqrt(np.mean(b*b)),1e-12)
    return np.sqrt(.5*a*a+.5*b*b)

def merge_rows(w,Z,k,imp):
    # Positive spherical clustering of parameter rows, not of activations.
    n=len(w); norms=np.maximum(np.linalg.norm(Z,axis=1),1e-9)
    U=Z/norms[:,None]; G=U@U.T
    mass=np.maximum((imp*norms)**2,1e-12)
    groups=[[i] for i in range(n)]
    def cost(ids):
        p=mass[ids]
        gg=G[np.ix_(ids,ids)]
        d=np.sqrt(max(p@gg@p,1e-16))
        dot=(gg@p)/d
        return float(np.sum(p*(1-np.maximum(dot,0)**2)))
    costs=[0.]*n
    while len(groups)>k:
        best=None
        for i in range(len(groups)):
            for j in range(i):
                ids=groups[i]+groups[j]
                val=cost(ids)-costs[i]-costs[j]
                if best is None or val<best[0]:
                    best=(val,i,j,ids)
        _,i,j,ids=best
        groups[j]=ids; costs[j]=cost(ids)
        groups.pop(i); costs.pop(i)
    T=np.zeros((k,n))
    for j,ids in enumerate(groups):
        p=mass[ids]
        den=np.sqrt(max(p@G[np.ix_(ids,ids)]@p,1e-16))
        T[j,ids]=p/(norms[ids]*den)
    B=T@w.reshape(n,-1)
    BZ=T@Z
    R=np.zeros((n,k))
    cross=Z@BZ.T
    for i in range(n):
        ids=np.argsort(cross[i])[-3:]
        ids=ids[cross[i,ids]>0]
        if len(ids):
            rr,_=nnls(BZ[ids].T,Z[i],maxiter=3000)
            R[i,ids]=rr
    err=np.linalg.norm((Z-R@BZ)*imp[:,None])/np.linalg.norm(Z*imp[:,None])
    print("merge",n,"->",k,"weighted tensor residual",round(err,4),
          "cluster sizes",sorted(map(len,groups)))
    return B.reshape((k,)+w.shape[1:]),T,R,norms,BZ

def merged_center(T,norm_new,norm_old,mu,beta,pooled=False):
    # Normalize positive merges using row-norm ratios; constants are weight-derived.
    weights=T*norm_new[None,:]
    denom=np.maximum(weights.sum(1),1e-9)
    if pooled:
        ratio=mu/np.maximum(norm_old,1e-9)
        return np.maximum((weights@ratio)/denom,.015)
    ratio=(mu-.5*beta)/np.maximum(norm_old,1e-9)
    return np.maximum((weights@ratio)/denom+.5*(T@beta),.015)
