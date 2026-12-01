
import numpy as np
from scipy.optimize import nnls

def spatial_metric(coords, rho):
    coords=np.asarray(coords)
    return rho**np.abs(coords[:,None,:]-coords[None,:,:]).sum(2)

def coords(n):
    return np.array([(i-n//2,j-n//2) for i in range(n) for j in range(n)])

def shrink5(w, rho=.85):
    a,b=coords(3),coords(5)
    C=spatial_metric(a,rho)
    cross=rho**np.abs(a[:,None,:]-b[None,:,:]).sum(2)
    T=np.linalg.solve(C,cross)
    v=np.linalg.solve(C,np.ones(9)); v/=v.sum()
    T += np.outer(v, np.ones(25)-T.sum(0))
    return (w.reshape(w.shape[0],w.shape[1],25)@T.T).reshape(w.shape[0],w.shape[1],3,3)

def pool_norm_shift(w, channel_metric, rho):
    # A fixed norm-based surrogate for the omitted 2x2 maximum.
    n,ci,kh,kw=w.shape
    S=np.zeros((4,n,ci,kh+1,kw+1))
    for t,(dy,dx) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        S[t,:,:,dy:dy+kh,dx:dx+kw]=w
    S-=S.mean(0,keepdims=True)
    pos=np.array([(i,j) for i in range(kh+1) for j in range(kw+1)])
    C=spatial_metric(pos,rho)
    Lc=np.linalg.cholesky(channel_metric+1e-10*np.eye(ci))
    Ls=np.linalg.cholesky(C+1e-10*np.eye(len(C)))
    M=np.einsum('tnip,ij,pq->tnjq',S.reshape(4,n,ci,-1),Lc,Ls,optimize=True)
    return 1.188*np.sqrt(np.mean(np.sum(M*M,axis=(2,3)),axis=0))

def metric_rows(w,b,rho=.6,channel_metric=None):
    n,ci,kh,kw=w.shape
    if channel_metric is None: channel_metric=np.eye(ci)
    pos=np.array([(i,j) for i in range(kh) for j in range(kw)])
    C=spatial_metric(pos,rho)
    Lc=np.linalg.cholesky(channel_metric+1e-9*np.eye(ci))
    Ls=np.linalg.cholesky(C+1e-9*np.eye(len(C)))
    M=np.einsum('nip,ij,pq->njq',w.reshape(n,ci,-1),Lc,Ls,optimize=True).reshape(n,-1)
    return np.c_[M,.5*b]

def conic_projection(M, selected, max_terms=3):
    basis=M[selected]
    P=np.zeros((len(M),len(selected)))
    for i in range(len(M)):
        if i in selected:
            P[i,selected.index(i)]=1
            continue
        coeff,_=nnls(basis.T,M[i],maxiter=1000)
        nz=np.flatnonzero(coeff>1e-10)
        if len(nz)>max_terms:
            nz=nz[np.argsort(coeff[nz]*np.linalg.norm(basis[nz],axis=1))[-max_terms:]]
            coeff[:]=0
            coeff[nz]=nnls(basis[nz].T,M[i],maxiter=1000)[0]
        P[i]=coeff
    return P

def compress(w,b,k,fanout,rho=.6,channel_metric=None):
    M=metric_rows(w,b,rho,channel_metric)
    norm=np.maximum(np.linalg.norm(M,axis=1),1e-10)
    cosine=(M@M.T)/np.outer(norm,norm)
    similarity=np.maximum(cosine,0)**2
    importance=(norm*np.maximum(fanout,1e-8))**2
    selected=[]; coverage=np.zeros(len(M))
    for _ in range(k):
        gain=(importance[:,None]*np.maximum(similarity-coverage[:,None],0)).sum(0)
        gain[selected]=-np.inf
        j=int(np.argmax(gain)); selected.append(j)
        coverage=np.maximum(coverage,similarity[:,j])
    P=conic_projection(M,selected)
    # Discrete refinements are scored exclusively by reconstruction of weight rows.
    def err(P,sel):
        return np.sum(fanout[:,None]**2*(M-P@M[sel])**2)
    loss=err(P,selected)
    for sweep in range(2):
        residual=np.sum((M-P@M[selected])**2,axis=1)*fanout**2
        proposals=np.argsort(-residual)[:min(10,len(M)-k)]
        improved=False
        for new in proposals:
            if int(new) in selected: continue
            # Try replacing the least useful, closely aligned representatives.
            candidates=np.argsort(-similarity[new,selected])[:4]
            for q in candidates:
                trial=selected.copy(); trial[int(q)]=int(new)
                Pt=conic_projection(M,trial)
                e=err(Pt,trial)
                if e<loss*(1-1e-7):
                    selected,P,loss=trial,Pt,e
                    improved=True
                    break
        if not improved: break
    denom=np.sum(fanout[:,None]**2*M*M)
    info={"selected":np.array(selected), "relative_weight_error":float(np.sqrt(loss/denom)),
          "projection_mass":P.sum(1), "metric_rows":M}
    return w[selected].copy(),b[selected].copy(),P,info

def fold_input(w,P):
    return np.einsum('oihw,ij->ojhw',w,P,optimize=True)
