# WHY: Optimize a 16-factor decomposition of weight-product tensors, without examples, outputs, or activations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from pathlib import Path

S=np.load('/work/source_weights.npz')
G=np.load('/work/geometry_initial.npz')
A,b,gam,beta,R,Vh=[G[k] for k in ['A','b','gam','beta','R','Vh']]
norm=np.linalg.norm(R,axis=1)
N0=R/norm[:,None]
base=np.median((gam/norm)**2)
alpha=np.linalg.solve((N0@N0.T)**2,(gam/norm)**2-base)
C=base*np.eye(128)+N0.T@(alpha[:,None]*N0)
ev,Q=eigh(C)
assert ev.min()>0
Cs=(Q*np.sqrt(ev))@Q.T
Ci=(Q*(1/np.sqrt(ev)))@Q.T
N=(R@Cs)/gam[:,None]
V=S['fc1_w'].astype(float)*gam[None,:]
q=np.linalg.solve(R,b-beta)
print("exact-metric eigenvalue range",ev.min(),ev.max())
print("normalized-row error",np.max(np.abs(np.linalg.norm(N,axis=1)-1)))
np.savez('/work/factor_geometry.npz',N=N,V=V,C=C,Cs=Cs,Ci=Ci,Vh=Vh,q=q,
         gam=gam,beta=beta)

code = r'''
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class WeightFactorization:
    def __init__(self,N,V,orders=(1,2,4,6),coeff=(1.,.4,.03,.01),ridge=0.002):
        self.N=N; self.V=V
        self.orders=np.array(orders); self.coeff=np.array(coeff); self.ridge=ridge
        self.K0=self.kernel(N@N.T)
        self.target=float(np.sum((V.T@V)*self.K0))
    def kernel(self,C,deriv=False):
        out=np.zeros_like(C)
        for p,a in zip(self.orders,self.coeff):
            if deriv: out+=a*p*C**(p-1)
            else: out+=a*C**p
        return out
    def evaluate(self,X,grad=True):
        X=X.reshape(16,-1)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        cross=self.N@D.T
        selfdot=D@D.T
        Kc=self.kernel(cross)
        Ks=self.kernel(selfdot)+self.ridge*np.eye(16)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.target-float(np.sum(B*E))
        if not grad: return val,D,E
        g=2*((E.T@E)*self.kernel(selfdot,True))@D
        g-=2*((self.V.T@E)*self.kernel(cross,True)).T@self.N
        g=(g-D*np.sum(g*D,axis=1,keepdims=True))/norms
        return val/self.target,g.ravel()/self.target
    def optimize(self,X,maxiter=1800):
        result=minimize(self.evaluate,X.ravel(),jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=2e-13,gtol=1e-8,maxcor=25,maxls=40))
        val,D,E=self.evaluate(result.x,False)
        return val,D,E,result
    def errors(self,D,E):
        c=self.N@D.T; d=D@D.T; a=self.N@self.N.T
        out=[]
        for p,w in zip(self.orders,self.coeff):
            target=np.sum((self.V.T@self.V)*a**p)
            error=target-2*np.sum((self.V.T@E)*c**p)+np.sum((E.T@E)*d**p)
            out.append((int(p),float(target),float(error),float(error/target)))
        return out
def spherical_centers(N,V,rng,k=16):
    weights=np.linalg.norm(V,axis=0)**2
    ids=[int(rng.choice(len(N),p=weights/weights.sum()))]
    for _ in range(1,k):
        dist=np.maximum(0,1-(N@N[ids].T).max(1))
        prob=weights*dist**2
        ids.append(int(rng.choice(len(N),p=prob/prob.sum())))
    D=N[ids].copy()
    for _ in range(100):
        labels=(N@D.T).argmax(1)
        old=D.copy()
        for j in range(k):
            ind=labels==j
            if ind.any():
                d=(weights[ind,None]*N[ind]).sum(0)
                D[j]=d/np.linalg.norm(d)
        if np.linalg.norm(D-old)<1e-8:break
    return D
'''
Path('/work/weight_factor.py').write_text(code)
exec(code)
obj=WeightFactorization(N,V)
rng=np.random.default_rng(174)
print("target tensor energies",obj.errors(N[:16],np.zeros((128,16))))
results=[]
_,_,linear_dirs=np.linalg.svd(V@N,full_matrices=False)
for seed in range(8):
    if seed==0:
        D=np.vstack((linear_dirs[:8],-linear_dirs[:8]))+.08*rng.normal(size=(16,128))
    elif seed==1:
        D=linear_dirs[:16]+.08*rng.normal(size=(16,128))
    else:
        D=spherical_centers(N,V,rng)
    val,D,E,res=obj.optimize(D)
    path=f'/work/factor_run_{seed}.npz'
    np.savez(path,D=D,E=E,value=val)
    results.append((val,path))
    print("run",seed,"relative objective",val/obj.target,"iterations",res.nit,
          "converged",res.success,"output-column norms",np.round(np.linalg.norm(E,axis=0),2),flush=True)
best=min(results)
print("best",best)
Z=np.load(best[1])
print("per-order weight reconstruction errors",obj.errors(Z['D'],Z['E']))
np.savez('/work/factor_best.npz',D=Z['D'],E=Z['E'],value=best[0])
