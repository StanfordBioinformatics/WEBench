# WHY: Compare hybrid low-rank matrix/tensor decompositions using only supplied-weight products.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,'/work')
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from weight_factor import spherical_centers

code=r'''
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class HybridFactorization:
    def __init__(self,N,V,m,coeff=(.4,.03,.01),orders=(2,4,6),ridge=.002):
        self.N=N;self.V=V;self.m=m;self.k=16-m
        self.coeff=coeff;self.orders=orders;self.ridge=ridge
        self.M=V@N
        self.other=float(np.sum((V.T@V)*self.kernel(N@N.T)))
        self.target=self.other+np.linalg.norm(self.M)**2
    def kernel(self,C,deriv=False):
        out=np.zeros_like(C)
        for p,a in zip(self.orders,self.coeff):
            out+=a*p*C**(p-1) if deriv else a*C**p
        return out
    def evaluate(self,x,grad=True):
        X=x[:self.k*self.N.shape[1]].reshape(self.k,-1)
        S=x[self.k*self.N.shape[1]:].reshape(self.m,-1)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        Sinv=solve(S@S.T,S,assume_a='pos')
        P=S.T@Sinv
        Dp=D-D@P
        Mp=self.M-self.M@P
        c=self.N@D.T; d=D@D.T
        Kc=self.N@Dp.T+self.kernel(c)
        Ks=Dp@D.T+self.kernel(d)+self.ridge*np.eye(self.k)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.other+np.linalg.norm(Mp)**2-np.sum(B*E)
        # Residual linear weight matrix is represented in the row space of S.
        H=(self.M-E@D)@Sinv.T
        if not grad:return float(val),D,E,S,H
        residual=E@Dp-Mp
        gD=2*E.T@residual
        gD+=2*((E.T@E)*self.kernel(d,True))@D
        gD-=2*((self.V.T@E)*self.kernel(c,True)).T@self.N
        gX=(gD-D*np.sum(gD*D,axis=1,keepdims=True))/norms
        Mres=self.M-E@D
        gS=-2*(Sinv@Mres.T)@(Mres-Mres@P)
        g=np.concatenate((gX.ravel(),gS.ravel()))
        return float(val/self.target),g/self.target
    def optimize(self,D,S,maxiter=1800):
        x=np.concatenate((D.ravel(),S.ravel()))
        result=minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=2e-13,gtol=1e-8,maxcor=30,maxls=40))
        val,D,E,S,H=self.evaluate(result.x,False)
        # Orthonormal coordinates for the linear subspace.
        _,_,S=np.linalg.svd(S,full_matrices=False)
        H=(self.M-E@D)@S.T
        return val,D,E,S,H,result
'''
Path('/work/hybrid_factor.py').write_text(code)
exec(code)

G=np.load('/work/factor_geometry.npz');O=np.load('/work/output_metric.npz')
N=G['N'];V=G['V'];Vw=O['Qh']@V
_,_,dirs=np.linalg.svd(Vw@N,full_matrices=False)
rng=np.random.default_rng(81203)
results=[]
for m in [2,4,6,8,10,12]:
    obj=HybridFactorization(N,Vw,m)
    best=None
    for run in range(6):
        if run==0:
            D=np.load('/work/weighted_factor_best.npz')['D'][:16-m]
        else:
            D=spherical_centers(N,Vw,rng,k=16-m)
        S0=dirs[:m].copy()
        val,D,Ew,L,Hw,res=obj.optimize(D,S0)
        # Recover the fc1-space factors through the same weight-only solve.
        Dp=D-D@L.T@L
        Kc=N@Dp.T+obj.kernel(N@D.T)
        Ks=Dp@D.T+obj.kernel(D@D.T)+obj.ridge*np.eye(16-m)
        E=solve(Ks,(V@Kc).T,assume_a='pos').T
        H=(V@N-E@D)@L.T
        if best is None or val<best[0]:
            path=f'/work/hybrid_m{m}.npz'
            np.savez(path,D=D,E=E,L=L,H=H,value=val,m=m)
            best=(val,path)
        print("linear",m,"run",run,"relative objective",round(val/obj.target,9),
              "iterations",res.nit,"converged",res.success,flush=True)
    results.append(best)
print("BEST HYBRID",min(results))
np.savez('/work/hybrid_best.npz',**dict(np.load(min(results)[1])))
