# WHY: Refine paired prototypes by joint least-squares objectives on weight matrices, not on network behavior.
import numpy as np
text=open('/work/paired.py').read()
# Rename the initializer so the refined version can reuse it.
text=text.replace('def paired_factor_weights(A,rank,','def initial_paired_factor_weights(A,rank,',1)
extra=r'''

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
'''
open('/work/paired.py','w').write(text+extra)
import sys
sys.path.insert(0,'/work')
from paired import paired_factor_weights
z=np.load('/work/source_weights.npz'); im=np.load('/work/input_metric.npz')
d=np.load('/work/contrast_directions.npz')
L=np.linalg.cholesky(im['metric']+1e-9*np.eye(27))
beta=z['conv1_b']+z['conv1_w'].sum((2,3))@im['offset']
A=np.c_[im['p1'].reshape(32,-1)@L,beta]
U,V,bound=paired_factor_weights(A,16,d['B1'],name='c1')
np.savez('/work/paired_c1_factor.npz',U=U,V=V)
print('Unweighted refined bound',np.linalg.norm(bound)/np.linalg.norm(A))
