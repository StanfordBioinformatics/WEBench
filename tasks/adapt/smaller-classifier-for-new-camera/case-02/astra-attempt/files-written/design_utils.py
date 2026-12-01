
import numpy as np
from scipy.special import ndtr

def coverage(w, size):
    h,q=w.shape[-2:]
    fy=1-np.abs(np.arange(h)-h//2)/size
    fx=1-np.abs(np.arange(q)-q//2)/size
    return np.einsum("oihw,h,w->oi",w,fy,fx)

def spatial_project(w, oldpos, newpos, length=1.3, ridge=.03):
    oldpos=np.asarray(oldpos,float); newpos=np.asarray(newpos,float)
    def cov(a,b):
        return np.exp(-np.sum((a[:,None]-b[None,:])**2,axis=-1)/(2*length**2))
    R=cov(newpos,newpos)+ridge*np.eye(len(newpos))
    P=np.linalg.solve(R,cov(newpos,oldpos)).T
    # Preserve each input channel's DC coefficient exactly.
    v=np.linalg.solve(R,np.ones(len(newpos)))
    v/=v.sum()
    P+=(1-P.sum(1))[:,None]*v[None,:]
    return np.einsum("oip,pq->oiq",w.reshape(w.shape[0],w.shape[1],-1),P),P

def patch_metric(channel, positions, length=1.3, common=.3):
    p=np.asarray(positions,float)
    R=common+(1-common)*np.exp(-np.sum((p[:,None]-p[None,:])**2,axis=-1)/(2*length**2))
    return np.kron(channel,R)

def shifted_metric(channel, positions, delta, length=1.3, common=.3):
    p=np.asarray(positions,float)
    d=p[:,None]-p[None,:]+np.asarray(delta)
    R=common+(1-common)*np.exp(-np.sum(d*d,axis=-1)/(2*length**2))
    return np.kron(channel,R)

def merge_filters(w, metric, count, importance):
    a=w.reshape(len(w),-1)
    gram=a@metric@a.T
    sig=np.sqrt(np.maximum(np.diag(gram),1e-12))
    ng=gram/np.outer(sig,sig)
    imp=np.maximum(np.asarray(importance)*sig**2,1e-10)
    imp/=np.mean(imp)
    groups=[[i] for i in range(len(w))]
    coeff=[np.eye(len(w))[i]*imp[i] for i in range(len(w))]
    def norm(c): return np.sqrt(max(float(c@ng@c),1e-15))
    while len(groups)>count:
        norms=[norm(c) for c in coeff]
        best=None
        for i in range(len(groups)):
            for j in range(i):
                cost=norms[i]+norms[j]-norm(coeff[i]+coeff[j])
                if best is None or cost<best[0]:
                    best=(cost,i,j)
        _,i,j=best
        groups[j]+=groups[i]
        coeff[j]+=coeff[i]
        del groups[i]; del coeff[i]
    P=np.array([c/sig/norm(c) for c in coeff])
    b=P@a
    ab=a@metric@b.T
    D=np.zeros((len(w),count))
    for j,ids in enumerate(groups):
        D[ids,j]=np.maximum(ab[ids,j],0)
    err=a-D@b
    rel=np.sqrt(max(float(np.einsum("ij,jk,ik->",err,metric,err)),0)
                /max(float(np.trace(gram)),1e-20))
    return b.reshape((count,)+w.shape[1:]),P,D,groups,rel

def pool_geometry(w, metric0, metricx, metricy, metricdiag):
    a=w.reshape(len(w),-1)
    var=np.einsum("ij,jk,ik->i",a,metric0,a)
    cx=np.einsum("ij,jk,ik->i",a,metricx,a)
    cy=np.einsum("ij,jk,ik->i",a,metricy,a)
    cd=np.einsum("ij,jk,ik->i",a,metricdiag,a)
    vx=np.maximum(2*(var-cx),0)
    vy=np.maximum(2*(var-cy),0)
    shift=(np.sqrt(vx)+np.sqrt(vy))/np.sqrt(2*np.pi)
    vm=(var+cx+cy+cd)/4
    vpool=np.maximum(vm+.25*(1-2/np.pi)*(vx+vy),.1*var)
    return shift,np.sqrt(vpool)

def normal_positive_coordinate(beta, sigma=1.):
    # A fixed analytic coordinate convention, not an evaluated activation.
    t=np.asarray(beta)/sigma
    return sigma*np.exp(-t*t/2)/np.sqrt(2*np.pi)+np.asarray(beta)*ndtr(t)

def relu_gram_prior(g):
    d=np.sqrt(np.maximum(np.diag(g),1e-12))
    return .25*g+(0.25-1/(2*np.pi))*g*g/np.outer(d,d)
