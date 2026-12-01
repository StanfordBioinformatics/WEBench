# WHY: Compute a coupled low-rank factorization of first- and second-order weight products only.
# The objective is algebraic tensor reconstruction; no network is run or sampled.
import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize
import time
W=np.load('/work/source_weights.npz')
scale=W['bn6_gamma']/np.sqrt(W['bn6_var']+1e-5)
A=W['conv6_w'].astype(float).reshape(128,-1)*scale[:,None]
n=np.linalg.norm(A,axis=1)
R=A/n[:,None]
U,sv,Q=svd(R,full_matrices=False)
X=U*sv
C=W['fc1_w'].astype(float)*n[None,:]
L=C@X
G=X@X.T
Cnorm2=np.sum((C.T@C)*G**2)
Lnorm2=np.sum(L**2)
k=12
ul,sl,vl=svd(L,full_matrices=False)
D0=ul[:,:k]*sl[:k]
V0=vl[:k].copy()
# Orient each term to have a nonnegative contraction with the second-order source tensor.
for j in range(k):
    corr=np.sum((C.T@D0[:,j])*(X@V0[j])**2)
    if corr<0:
        D0[:,j]*=-1
        V0[j]*=-1
lam=0.25
def unpack(z):
    D=z[:128*k].reshape(128,k)
    raw=z[128*k:256*k].reshape(k,128)
    norms=np.linalg.norm(raw,axis=1)
    V=raw/norms[:,None]
    s=z[256*k:]
    return D,raw,norms,V,s
def obj(z):
    D,raw,norms,V,s=unpack(z)
    resid=D@V-L
    e1=np.sum(resid**2)
    H=V@V.T
    K=X@V.T
    E=D*s
    EE=E.T@E
    CE=C.T@E
    e2=Cnorm2+np.sum(EE*H**2)-2*np.sum(CE*K**2)
    gD=2*resid@V.T
    gV=2*D.T@resid
    gE=2*(E@(H**2)-C@(K**2))
    gV+=lam*4*((EE*H)@V-(CE*K).T@X)
    gD+=lam*gE*s
    gs=lam*np.sum(gE*D,axis=0)
    graw=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norms[:,None]
    grad=np.concatenate([gD.ravel(),graw.ravel(),gs])
    return (e1+lam*e2)/Lnorm2,grad/Lnorm2
bounds=[(None,None)]*(256*k)+[(0,2)]*k
solutions=[]
for seed in [0,1,2,3]:
    rng=np.random.default_rng(seed)
    if seed==0:
        D,V=D0.copy(),V0.copy()
    else:
        rot=np.linalg.qr(rng.normal(size=(k,k)))[0]
        D=D0@rot
        V=rot.T@V0
        for j in range(k):
            if np.sum((C.T@D[:,j])*(X@V[j])**2)<0:
                D[:,j]*=-1
                V[j]*=-1
    s=np.full(k,0.15)
    z=np.concatenate([D.ravel(),V.ravel(),s])
    start=time.time()
    result=minimize(obj,z,jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':1800,'ftol':2e-12,'gtol':2e-7,'maxcor':25})
    D,_,_,V,s=unpack(result.x)
    e1=np.sum((D@V-L)**2)
    H=V@V.T; K=X@V.T; E=D*s
    e2=Cnorm2+np.sum((E.T@E)*H**2)-2*np.sum((C.T@E)*K**2)
    print('seed',seed,'iterations',result.nit,'seconds',round(time.time()-start,1),
          'objective',result.fun,'linear residual fraction',e1/Lnorm2,
          'second-order residual fraction',e2/Cnorm2,'s',np.round(s,4))
    np.savez(f'/work/tensor_factors_{seed}.npz',D=D,V=V,s=s,Q=Q,X=X,n=n,
             objective=result.fun,e1=e1,e2=e2)
    solutions.append((result.fun,seed))
print('source norms squared',Lnorm2,Cnorm2)
print('linear-only objective',(np.sum(sl[k:]**2)+lam*Cnorm2)/Lnorm2)
print('best algebraic objective',min(solutions))
