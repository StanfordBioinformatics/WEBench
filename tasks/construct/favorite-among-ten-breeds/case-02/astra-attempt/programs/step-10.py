# WHY: Replace dense semi-NMF with positive one-prototype channel merging, so each ReLU approximation has a direct weight-distance bound.
import numpy as np
path='/work/compression.py'
text=open(path).read()
text=text.replace('def factor_weights(A, rank,','def dense_factor_weights(A, rank,',1)
hard=r'''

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
'''
open(path,'w').write(text+hard)
print('Installed one-prototype factorization.')
