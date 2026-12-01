# WHY: Implement polarity-paired weight factorization and compare analytic weight-distance bounds, without evaluating activations.
import numpy as np
code=r'''

def paired_factor_weights(A,rank,B=None,seeds=16,name=""):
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
'''
open('/work/paired.py','w').write('import numpy as np\n'+code)
import sys
sys.path.insert(0,'/work')
from paired import paired_factor_weights
z=np.load('/work/source_weights.npz'); im=np.load('/work/input_metric.npz')
d=np.load('/work/contrast_directions.npz')
f=np.load('/work/front_factors.npz'); fw=np.load('/work/front_weights.npz')
L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[im['p1'].reshape(32,-1)@L,beta]
U,V,bound=paired_factor_weights(A,16,d['B1'],name='c1')
oldV=np.c_[fw['c1_w'].reshape(16,-1)@L,f['beta1']]
oldbound=np.linalg.norm(A-f['U1']@oldV,axis=1)
print('Unweighted direct replacement bound:',np.linalg.norm(oldbound)/np.linalg.norm(A))
print('Unweighted paired bound:',np.linalg.norm(bound)/np.linalg.norm(A))
np.savez('/work/paired_c1_factor.npz',U=U,V=V)
