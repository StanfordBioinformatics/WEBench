import numpy as np


def initial_paired_factor_weights(A,rank,B=None,seeds=16,name=""):
    n,d=A.shape; k=rank//2
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        rw=np.ones(n)
    else:
        imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        rw=np.clip((imp/np.median(imp))**.35,.5,2.)
    rw/= (norms/np.median(norms))**.25
    unit=A/norms[:,None]
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(8173+seed)
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for j in range(1,k):
            residual=np.minimum(residual,1-(unit@unit[ids[-1]])**2)
            residual[ids]=0
            score=np.maximum(residual,0)*(rw*norms)
            idx=int(np.argmax(score)) if seed==0 else int(rng.choice(n,p=score/score.sum()))
            ids.append(idx)
        V=unit[ids].copy()
        prev=None
        for it in range(60):
            dot=A@V.T
            assignment=np.argmax(np.abs(dot),axis=1)
            used=np.bincount(assignment,minlength=k)
            for kk in np.flatnonzero(used==0):
                err=norms**2-dot[np.arange(n),assignment]**2
                err[used[assignment]<=1]=-np.inf
                ii=int(np.argmax(err*rw**2))
                used[assignment[ii]]-=1; assignment[ii]=kk; used[kk]+=1
                V[kk]=unit[ii]
            for kk in range(k):
                ids_k=np.flatnonzero(assignment==kk)
                group=A[ids_k]*rw[ids_k,None]
                # Principal direction of a group of source-weight rows.
                _,_,vt=np.linalg.svd(group,full_matrices=False)
                vv=vt[0]
                if vv@V[kk]<0: vv=-vv
                V[kk]=vv
            dot=A@V.T
            ids_k=np.argmax(np.abs(dot),axis=1)
            N=np.zeros((n,k))
            N[np.arange(n),ids_k]=np.abs(dot[np.arange(n),ids_k])
            P=np.linalg.solve(V@V.T+1e-9*np.eye(k),V@A.T).T
            elin=np.linalg.norm(A-P@V,axis=1)
            eabs=np.sqrt(np.maximum(norms**2-N.sum(1)**2,0))
            bound=.5*(elin+eabs)
            score=np.sum((rw*bound)**2)
            if best is None or score<best[0]:
                best=(score,V.copy(),P.copy(),N.copy(),bound.copy(),elin.copy(),eabs.copy())
            if prev is not None and np.array_equal(prev,assignment):
                break
            prev=assignment.copy()
    score,V,P,N,bound,elin,eabs=best
    med=np.median(norms)
    V*=med; P/=med; N/=med
    decoder=np.c_[.5*(N+P),.5*(N-P)]
    basis=np.r_[V,-V]
    print(name,'paired relative bound',np.sqrt(score/np.sum((rw*norms)**2)),
          'linear residual',np.linalg.norm(A-decoder@basis)/np.linalg.norm(A),
          'absolute-part residual',np.linalg.norm(eabs)/np.linalg.norm(A))
    return decoder,basis,bound

def paired_direction(U,A,V,m):
    k=V.shape[0]//2
    N=U[:,:k]+U[:,k:]
    na=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    nv=np.linalg.norm(V[:k],axis=1)
    # ReLU(z)+ReLU(-z)=|z|; only bias-derived directions enter this transfer.
    absdir=np.maximum(2*m-A[:,-1],.02)
    q=absdir/na
    med=np.median(q)
    q=np.clip(q,.25*med,3*med)
    weights=(N*nv[None,:]/na[:,None])**2
    qv=weights.T@q/np.maximum(weights.sum(0),1e-12)
    absolute=nv*qv
    beta=V[:k,-1]
    return np.maximum(np.r_[.5*(absolute+beta),.5*(absolute-beta)],.005)


def paired_factor_weights(A,rank,B=None,seeds=16,name=""):
    U0,V0,_=initial_paired_factor_weights(A,rank,B,seeds=seeds,name=name+' initial')
    n,d=A.shape; k=rank//2
    norm=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None: imp=np.ones(n)
    else:
        imp=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        imp=np.clip((imp/np.median(imp))**.35,.5,2.)
    rw=imp/(norm/np.median(norm))**.25
    WA=rw[:,None]**2*A
    initial=V0[:k]/np.linalg.norm(V0[:k],axis=1,keepdims=True)
    _,_,svd=np.linalg.svd(A*rw[:,None],full_matrices=False)
    best=None
    for init in [initial,svd[:k]]:
        for lam in [.25,.5,1.,2.,4.]:
            V=init.copy()
            for it in range(60):
                V/=np.maximum(np.linalg.norm(V,axis=1,keepdims=True),1e-12)
                dot=A@V.T
                ix=np.argmax(np.abs(dot),axis=1)
                Q=np.zeros((n,k)); Q[np.arange(n),ix]=dot[np.arange(n),ix]
                N=np.abs(Q)
                P=np.linalg.solve(V@V.T+1e-9*np.eye(k),V@A.T).T
                elin=np.linalg.norm(A-P@V,axis=1)
                eabs=np.linalg.norm(A-Q@V,axis=1)
                bound=.5*(elin+eabs)
                score=np.sum((rw*bound)**2)
                if best is None or score<best[0]:
                    best=(score,V.copy(),P.copy(),N.copy(),bound.copy(),elin.copy(),eabs.copy())
                H=P.T@(rw[:,None]**2*P)+lam*Q.T@(rw[:,None]**2*Q)
                rhs=(P+lam*Q).T@WA
                Vnew=np.linalg.solve(H+1e-8*np.trace(H)/k*np.eye(k),rhs)
                if np.linalg.norm(Vnew-V)<1e-7*np.linalg.norm(V): break
                V=Vnew
    score,V,P,N,bound,elin,eabs=best
    scale=np.median(norm)
    basis=np.r_[V*scale,-V*scale]
    decoder=np.c_[.5*(N+P),.5*(N-P)]/scale
    print(name,'refined paired relative bound',np.sqrt(score/np.sum((rw*norm)**2)),
          'linear residual',np.linalg.norm(elin)/np.linalg.norm(A),
          'absolute-part residual',np.linalg.norm(eabs)/np.linalg.norm(A))
    return decoder,basis,bound
