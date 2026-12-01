
import numpy as np
from scipy.optimize import nnls

def dense_factor_weights(A, rank, B=None, strength=1., seeds=3, iterations=90, name=""):
    # A contains whitened kernel coefficients and a centered bias coefficient.
    n,d=A.shape
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        importance=np.ones(n)
        B=np.zeros((1,n))
    else:
        importance=np.maximum(np.linalg.norm(B,axis=0),1e-8)
        importance=(importance/np.median(importance))**.35
        importance=np.clip(importance,.5,2.)
    # Keep the scale weighting gentle; do not suppress high-energy filters.
    rw=importance/(norms/np.median(norms))**.25
    M=np.diag(rw*rw)
    bb=B.T@B
    if np.trace(bb)>0:
        M += strength*np.trace(M)/np.trace(bb)*bb
    MA=M@A
    anorm=float(np.sum(A*MA))
    best=None
    for seed in range(seeds):
        rng=np.random.default_rng(1051+seed)
        # Positive-cone farthest-point initialization, using only weight rows.
        unit=A/norms[:,None]
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for _ in range(1,rank):
            cos=np.maximum(unit@unit[ids[-1]],0)
            residual=np.minimum(residual,1-cos*cos)
            residual[ids]=0
            score=residual*(rw*norms)**.7
            if seed==0:
                idx=int(np.argmax(score))
            else:
                idx=int(rng.choice(n,p=score/score.sum()))
            ids.append(idx)
        V=A[ids].copy()
        U=np.zeros((n,rank))
        # NNLS on rows of the weight tensor, not on network responses.
        for i in range(n):
            U[i]=nnls(V.T,A[i],maxiter=20*rank)[0]
        last=np.inf
        for it in range(iterations):
            H=U.T@M@U
            ridge=1e-8*np.trace(H)/rank+1e-12
            V=np.linalg.solve(H+ridge*np.eye(rank),U.T@MA)
            # Fix factor scale; all decoder entries remain nonnegative.
            vnorm=np.maximum(np.linalg.norm(V,axis=1),1e-10)
            V/=vnorm[:,None]
            U*=vnorm[None,:]
            VV=V@V.T
            C=MA@V.T
            lip=max(np.linalg.eigvalsh(M)[-1]*np.linalg.eigvalsh(VV)[-1],1e-12)
            step=1/lip
            Y=U.copy(); old=U.copy(); t=1.
            # A small L1 penalty favors localized channel merges.
            penalty=.0008*np.sqrt(anorm/max(n*d,1))
            for j in range(45):
                new=np.maximum(Y-step*(M@Y@VV-C+penalty),0)
                tn=.5*(1+np.sqrt(1+4*t*t))
                Y=new+(t-1)/tn*(new-old)
                old=new; t=tn
            U=old
            if it%10==0 or it==iterations-1:
                E=A-U@V
                loss=float(np.sum(E*(M@E)))
                if abs(last-loss)<1e-8*anorm:
                    break
                last=loss
        E=A-U@V
        loss=float(np.sum(E*(M@E)))
        if best is None or loss<best[0]:
            best=(loss,U.copy(),V.copy())
    loss,U,V=best
    # Balance scales without changing either factor product.
    med=np.median(norms)
    V*=med; U/=med
    rel=np.linalg.norm(A-U@V)/np.linalg.norm(A)
    cos=np.sum(A*(U@V),1)/(norms*np.maximum(np.linalg.norm(U@V,axis=1),1e-10))
    print(name,'weighted relative error',np.sqrt(loss/anorm),
          'ordinary relative error',rel,'row cosine quantiles',np.percentile(cos,[0,25,50,75,100]),
          'decoder effective width',np.median(U.sum(1)**2/np.maximum((U*U).sum(1),1e-15)))
    return U,V

def compressed_direction(U,A,V,m):
    # Transfer the bias-implied direction with a homogeneous weight-norm rule.
    na=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    nv=np.maximum(np.linalg.norm(V,axis=1),1e-10)
    q=m/na
    positive=q[q>0]
    med=np.median(positive)
    q=np.clip(q,.2*med,3.*med)
    contributions=(U*nv[None,:]/na[:,None])**2
    qq=(contributions.T@q)/np.maximum(contributions.sum(0),1e-12)
    return np.maximum(nv*qq,1e-6)

def whitening_matrix(chscale,spatial):
    L=np.linalg.cholesky(spatial+1e-9*np.eye(len(spatial)))
    return np.kron(np.diag(chscale),L)

def compress_conv(w,b,rank,B,minput,moutput,spatial,strength=1.,name="",seeds=3):
    from algebra import valid_sum
    n,inc,kh,kw=w.shape
    # The caller supplies centered preactivation bias b, not the raw convolution bias.
    cs=np.maximum(minput,.15*np.median(minput))
    cs=cs/np.mean(cs)
    L=whitening_matrix(cs,spatial)
    aw=w.reshape(n,-1)@L
    A=np.c_[aw,b]
    U,V=factor_weights(A,rank,B,strength,seeds=seeds,name=name)
    neww=np.linalg.solve(L.T,V[:,:-1].T).T.reshape(rank,inc,kh,kw)
    newbeta=V[:,-1]
    mnew=compressed_direction(U,A,V,moutput)
    return neww,newbeta,U,mnew


def factor_weights(A, rank, B=None, strength=1., seeds=3, iterations=90, name=""):
    n,d=A.shape
    norms=np.maximum(np.linalg.norm(A,axis=1),1e-10)
    if B is None:
        importance=np.ones(n); B=np.zeros((1,n))
    else:
        importance=np.maximum(np.linalg.norm(B,axis=0),1e-10)
        importance=np.clip((importance/np.median(importance))**.35,.5,2.)
    rw=importance/(norms/np.median(norms))**.25
    M=np.diag(rw*rw)
    bb=B.T@B
    if np.trace(bb)>0:
        # The full class-product metric is deliberately weaker than local reconstruction.
        M+=.30*strength*np.trace(M)/np.trace(bb)*bb
    MA=M@A
    anorm=float(np.sum(A*MA))
    unit=A/norms[:,None]
    best=None
    for seed in range(max(seeds,8)):
        rng=np.random.default_rng(1937+seed)
        ids=[int(np.argmax(rw*norms)) if seed==0 else int(rng.choice(n))]
        residual=np.ones(n)
        for j in range(1,rank):
            residual=np.minimum(residual,1-np.maximum(unit@unit[ids[-1]],0)**2)
            residual[ids]=0
            score=residual*(rw*norms)**1.0
            ix=int(np.argmax(score)) if seed==0 else int(rng.choice(n,p=score/score.sum()))
            ids.append(ix)
        V=unit[ids].copy()
        prev=None
        for it in range(min(iterations,55)):
            vn=np.maximum(np.linalg.norm(V,axis=1),1e-10)
            V/=vn[:,None]
            dot=A@V.T
            assignment=np.argmax(dot,axis=1)
            coef=np.maximum(dot[np.arange(n),assignment],1e-8)
            # Ensure each channel is actually used.
            used=np.bincount(assignment,minlength=rank)
            for k in np.flatnonzero(used==0):
                errs=(norms**2-coef**2)*rw**2
                errs[used[assignment]<=1]=-np.inf
                i=int(np.argmax(errs))
                used[assignment[i]]-=1
                assignment[i]=k; coef[i]=norms[i]
                used[k]+=1; V[k]=unit[i]
            U=np.zeros((n,rank)); U[np.arange(n),assignment]=coef
            H=U.T@M@U
            V=np.linalg.solve(H+1e-10*np.trace(H)/rank*np.eye(rank),U.T@MA)
            E=A-U@V
            loss=float(np.sum(E*(M@E)))
            # Local error remains part of the metric even for class-sensitive merges.
            if best is None or loss<best[0]:
                best=(loss,U.copy(),V.copy())
            if prev is not None and np.array_equal(prev,assignment):
                break
            prev=assignment.copy()
    loss,U,V=best
    vn=np.maximum(np.linalg.norm(V,axis=1),1e-10)
    target=np.median(norms)
    U*=vn[None,:]/target
    V*=target/vn[:,None]
    E=A-U@V
    approx=U@V
    cos=np.sum(A*approx,1)/(norms*np.maximum(np.linalg.norm(approx,axis=1),1e-10))
    print(name,'weighted relative error',np.sqrt(loss/anorm),
          'ordinary relative error',np.linalg.norm(E)/np.linalg.norm(A),
          'row cosine quantiles',np.percentile(cos,[0,25,50,75,100]),
          'decoder nonzeros per row',np.unique((U>0).sum(1)))
    return U,V
