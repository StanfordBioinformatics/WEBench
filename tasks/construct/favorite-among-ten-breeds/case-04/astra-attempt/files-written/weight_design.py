
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

def spatial_metric(coords):
    p=np.asarray(coords,float)
    d2=((p[:,None,:]-p[None,:,:])**2).sum(-1)
    return (.06*np.exp(-d2/(2*.4**2))
            +.16*np.exp(-d2/(2*1.0**2))
            +.33*np.exp(-d2/(2*2.5**2))
            +.45*np.exp(-d2/(2*8.0**2)))

def psqrt(C):
    v,u=np.linalg.eigh((C+C.T)/2)
    return (u*np.sqrt(np.maximum(v,1e-10)))@u.T

def project_kernel(K, oldcoords, newcoords, channel_metric, mean_in=None, gaincap=1.4):
    # Weighted projection of kernel coefficients; exact per-channel DC constraint.
    oldcoords=np.asarray(oldcoords,float); newcoords=np.asarray(newcoords,float)
    C=spatial_metric(np.vstack([oldcoords,newcoords]))
    n=len(oldcoords); Coo=C[:n,:n]; Cnn=C[n:,n:]; Con=C[:n,n:]
    R=np.linalg.solve(Cnn,Con.T).T
    z=np.linalg.solve(Cnn,np.ones(len(newcoords)))
    R+=(1-R.sum(1))[:,None]*(z/z.sum())[None,:]
    A=K.reshape(K.shape[0],K.shape[1],n)
    B=A@R
    eo=np.einsum('oip,ij,pq,ojq->o',A,channel_metric,Coo,A,optimize=True)
    en=np.einsum('oip,ij,pq,ojq->o',B,channel_metric,Cnn,B,optimize=True)
    gain=np.clip(np.sqrt(np.maximum(eo,1e-12)/np.maximum(en,1e-12)),1,gaincap)
    if mean_in is None:
        # Preserve color/DC coefficients while restoring some lost AC norm.
        dc=B.mean(-1,keepdims=True)
        B=dc+(B-dc)*gain[:,None,None]
        db=np.zeros(len(B))
    else:
        oldsum=B.sum(-1)
        B*=gain[:,None,None]
        db=(oldsum-B.sum(-1))@mean_in
    return B,db,Cnn,dict(retained=en/np.maximum(eo,1e-12),gain=gain)

def merge(K,b,means,r,metric,importance=None,seeds=32,input_center=None,bias_metric=1.0):
    n=len(K); shape=K.shape[1:]
    center=np.zeros(K[0].size) if input_center is None else np.asarray(input_center).reshape(-1)
    bc=b+K.reshape(n,-1)@center
    A=np.c_[K.reshape(n,-1),bc]/means[:,None]
    G=np.zeros((A.shape[1],A.shape[1]))
    G[:-1,:-1]=metric
    G[-1,-1]=bias_metric
    root=psqrt(G)
    F=A@root
    norms=np.sqrt((F*F).sum(1))
    U=F/np.maximum(norms[:,None],1e-12)
    if importance is None: importance=np.ones(n)
    # Importance is the squared magnitude of outgoing parameter columns.
    wt=np.maximum(importance,1e-12)*means**2*norms**2
    wt/=wt.mean()
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(seed+1401)
        ids=[int(rng.choice(n,p=wt/wt.sum()))]
        for j in range(1,r):
            c=np.maximum(0,U@U[ids].T).max(1)
            prob=wt*(1-c*c)
            prob[ids]=0
            if prob.sum()<1e-15:
                ids.append(next(i for i in range(n) if i not in ids))
            else:
                ids.append(int(rng.choice(n,p=prob/prob.sum())))
        V=U[ids].copy()
        prev=None
        for it in range(80):
            cs=U@V.T
            lab=cs.argmax(1)
            if prev is not None and np.array_equal(lab,prev): break
            prev=lab.copy()
            for j in range(r):
                ix=np.where(lab==j)[0]
                if not len(ix):
                    loss=wt*(1-np.maximum(cs.max(1),0)**2)
                    V[j]=U[np.argmax(loss)]
                    continue
                z=(U[ix]*wt[ix,None]).sum(0)
                V[j]=z/max(np.linalg.norm(z),1e-12)
        cs=U@V.T
        loss=np.sum(wt*(1-np.maximum(cs.max(1),0)**2))
        if best is None or loss<best[0]:
            best=(loss,lab.copy(),V.copy())
    loss,lab,V=best
    prototypes=np.zeros((r,A.shape[1]))
    D=np.zeros((n,r))
    for j in range(r):
        ix=np.where(lab==j)[0]
        if not len(ix):
            ix=np.array([np.argmax(wt*(1-np.maximum(U@V.T,0).max(1)**2))])
        z=(A[ix]/norms[ix,None]*wt[ix,None]).sum(0)
        zf=z@root
        z/=max(np.linalg.norm(zf),1e-12)
        scale=np.average(norms[ix],weights=wt[ix])
        prototypes[j]=z*scale
    PF=prototypes@root
    Pnorm=np.sqrt((PF*PF).sum(1))
    cos=F@PF.T/(norms[:,None]*Pnorm[None,:])
    for i in range(n):
        j=int(cos[i].argmax())
        # Keep the decoder sparse; only exceptionally aligned alternatives are
        # allowed to share a source unit.
        near=np.where(cos[i] >= max(.86,cos[i,j]-.04))[0]
        if j not in near: near=np.r_[j,near]
        near=near[np.argsort(-cos[i,near])[:3]]
        coef=nnls(PF[near].T,F[i])[0]
        D[i,near]=means[i]*coef
    raw=prototypes[:,:-1].reshape((r,)+shape)
    bias=prototypes[:,-1]-raw.reshape(r,-1)@center
    # A PSD channel-alignment metric derived only from prototype weight vectors.
    PG=raw.reshape(r,-1)@metric@raw.reshape(r,-1).T
    R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-15))
    chan=(np.pi-1)*(.7*R+.3*R*R)
    chan=(chan+chan.T)/2+1e-5*np.eye(r)
    residual=F-(D/means[:,None])@PF
    err=np.sqrt(np.sum(wt*np.sum(residual**2,1)/(norms**2))/wt.sum())
    return raw,bias,D,chan,dict(loss=loss,relative_error=err,groups=lab)

def valid_sum(K,n,dilation=1):
    h,w=K.shape[-2:]
    yy=(np.arange(h)-h//2)*dilation
    xx=(np.arange(w)-w//2)*dilation
    mask=(1-np.abs(yy)/n)[:,None]*(1-np.abs(xx)/n)[None,:]
    return np.einsum('oiyx,yx->oi',K,mask)

def expand_group(K):
    B=np.zeros((96,96,3,3))
    for g in range(4):
        B[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
    return B


def conv_center(channels,kh,kw,n,stride=1,dilation=1):
    out=(n+2*(kh//2)-dilation*(kh-1)-1)//stride+1
    ys=np.arange(out)*stride
    xs=np.arange((n+2*(kw//2)-dilation*(kw-1)-1)//stride+1)*stride
    ym=np.array([np.mean((ys+(i-kh//2)*dilation>=0)&
                         (ys+(i-kh//2)*dilation<n)) for i in range(kh)])
    xm=np.array([np.mean((xs+(i-kw//2)*dilation>=0)&
                         (xs+(i-kw//2)*dilation<n)) for i in range(kw)])
    return np.broadcast_to(ym[:,None]*xm[None,:],(channels,kh,kw)).copy()


def merge_refined(K,b,means,r,metric,importance=None,seeds=32,input_center=None):
    raw,bias,D,chan,st=merge(K,b,means,r,metric,importance,seeds,input_center)
    n=len(K); shape=K.shape[1:]
    center=np.zeros(K[0].size) if input_center is None else np.asarray(input_center).reshape(-1)
    A=np.c_[K.reshape(n,-1),b+K.reshape(n,-1)@center]/means[:,None]
    G=np.zeros((A.shape[1],A.shape[1])); G[:-1,:-1]=metric; G[-1,-1]=1
    root=psqrt(G); F=A@root
    P=np.c_[raw.reshape(r,-1),bias+raw.reshape(r,-1)@center]
    P0=P.copy()
    norm0=np.linalg.norm(P0@root,axis=1)
    importance=np.ones(n) if importance is None else importance
    wt=importance*means**2
    wt/=wt.mean()
    def decode(P):
        PF=P@root
        cos=F@PF.T/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(PF,axis=1)[None,:])
        Q=np.zeros((n,r))
        for i in range(n):
            ids=np.argsort(-cos[i])[:4]
            ids=ids[cos[i,ids]>=max(.35,.55*cos[i,ids[0]])]
            if not len(ids): ids=np.array([np.argmax(cos[i])])
            Q[i,ids]=nnls(PF[ids].T,F[i])[0]
        return Q
    Q=decode(P)
    for it in range(4):
        H=(Q.T*wt)@Q
        B=(Q.T*wt)@A
        ridge=.3*np.trace(H)/r
        Pnew=np.linalg.solve(H+ridge*np.eye(r),B+ridge*P0)
        P=.65*Pnew+.35*P
        P*= (norm0/np.maximum(np.linalg.norm(P@root,axis=1),1e-12))[:,None]
        Q=decode(P)
    err=np.sqrt(np.sum(wt[:,None]*((A-Q@P)@root)**2)/
                np.sum(wt[:,None]*(A@root)**2))
    cosine=np.sum((P@root)*(P0@root),axis=1)/(norm0**2)
    raw=P[:,:-1].reshape((r,)+shape)
    bias=P[:,-1]-raw.reshape(r,-1)@center
    PG=raw.reshape(r,-1)@metric@raw.reshape(r,-1).T
    R=PG/np.sqrt(np.maximum(np.diag(PG)[:,None]*np.diag(PG)[None,:],1e-15))
    chan=(np.pi-1)*(.7*R+.3*R*R)+1e-5*np.eye(r)
    st=dict(relative_error=err,prototype_cosine=cosine)
    print('anchored merge',n,'to',r,'relative tensor error',round(err,4),
          'prototype cos',np.round(np.quantile(cosine,[0,.5,1]),3))
    return raw,bias,means[:,None]*Q,chan,st
