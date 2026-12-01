# WHY: Implement channel factorization scored only by tensor reconstruction and algebraic class-contrast products.
import numpy as np
code=r'''
import numpy as np
from scipy.optimize import nnls

def factor_weights(A, rank, B=None, strength=1., seeds=3, iterations=90, name=""):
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
'''
open('/work/compression.py','w').write(code)
print("Wrote /work/compression.py")
# Algebraic class-sensitive directions; these are matrix products of source tensors.
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
s=z['subset'].astype(int)
F=z['fc2_w'][s].copy(); F-=F.mean(0)
B6=F@z['fc1_w']
B5=B6@a['k6']; B4=B5@a['k5']; B3=B4@(np.eye(96)+a['k4'])
B2=B3@a['k3']; B1=B2@a['k2']
np.savez('/work/contrast_directions.npz',F=F,B1=B1,B2=B2,B3=B3,B4=B4,B5=B5,B6=B6)
for name,x in [('B1',B1),('B2',B2),('B3',B3),('B5',B5),('B6',B6)]:
    print(name,'column norm range',np.percentile(np.linalg.norm(x,axis=0),[0,25,50,75,100]))
