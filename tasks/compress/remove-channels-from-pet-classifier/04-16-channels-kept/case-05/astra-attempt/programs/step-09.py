# WHY: Factor convolution-and-pooling weight tensors, including overlap; all optimization targets remain weight products.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,'/work')
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.linalg import solve
from scipy.optimize import minimize
from weight_factor import spherical_centers

G=np.load('/work/pooled_geometry.npz')
S=np.load('/work/source_weights.npz')
rho=float(G['rho'])
# Horizontal correlation summary from convolution-5 weight autocorrelations.
W5=S['conv5_w'].astype(float).reshape(128,96,7)
J=np.einsum('ict,ics->its',W5,W5)
lags=np.arange(7)
den=np.einsum('its,ts->i',J,rho**np.abs(lags[:,None]-lags[None,:]))
t=S['bn5_beta']/S['bn5_gamma']
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
p=ndtr(t)
mean=phi+t*p
var=(1+t*t)*p+t*phi-mean*mean
hc=[]
for d in range(8):
    c=np.einsum('its,ts->i',J,rho**np.abs(d+lags[:,None]-lags[None,:]))/den
    value=(p*p*c+.5*phi*phi*c*c)/var
    hc.append(1. if d==0 else float(np.mean(value)))
hc=np.array(hc)
def hpool(order):
    return (8+2*np.sum(np.arange(7,0,-1)*hc[1:]**order))/64
coeff=np.array([.4,.03,.01])*np.array([hpool(n)/hpool(1) for n in [2,4,6]])
print("horizontal weight-correlation summary",np.round(hc,4))
print("pooling-adjusted tensor coefficients",coeff)
np.savez('/work/pooled_objective_settings.npz',coeff=coeff,hc=hc)

code=r'''
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
class PooledFactorization:
    def __init__(self,N,V,Rpq,coeff,m=0,orders=(2,4,6),ridge=.0003):
        self.N=N;self.V=V;self.m=m;self.k=16-m
        self.coeff=np.asarray(coeff);self.orders=orders;self.ridge=ridge
        self.R=Rpq.reshape(-1,N.shape[1],N.shape[1])
        self.Rbar=self.R.mean(0)
        self.NR=np.matmul(N,self.R)
        self.M=V@N
        self.K0=self.kernel(np.matmul(self.NR,N.T)).mean(0)
        self.other=float(np.sum((V.T@V)*self.K0))
        self.target=self.other+float(np.sum((self.M@self.Rbar)*self.M))
    def kernel(self,C,deriv=False):
        result=np.zeros_like(C)
        for p,c in zip(self.orders,self.coeff):
            result+=c*p*C**(p-1) if deriv else c*C**p
        return result
    def evaluate(self,x,grad=True):
        d=self.N.shape[1]
        X=x[:self.k*d].reshape(self.k,d)
        norms=np.linalg.norm(X,axis=1,keepdims=True)
        D=X/norms
        if self.m:
            S=x[self.k*d:].reshape(self.m,d)
            SR=S@self.Rbar
            invSR=solve(SR@S.T,SR,assume_a='pos')
            Rproj=self.Rbar-SR.T@invSR
        else:
            S=np.zeros((0,d));Rproj=self.Rbar
        c=np.matmul(self.NR,D.T)
        DR=np.matmul(D,self.R)
        g=np.matmul(DR,D.T)
        Kc=self.N@Rproj@D.T+self.kernel(c).mean(0)
        Ks=D@Rproj@D.T+self.kernel(g).mean(0)+self.ridge*np.eye(self.k)
        B=self.V@Kc
        E=solve(Ks,B.T,assume_a='pos').T
        val=self.other+np.sum((self.M@Rproj)*self.M)-np.sum(B*E)
        Mres=self.M-E@D
        H=Mres@invSR.T if self.m else np.zeros((self.V.shape[0],0))
        if not grad:return float(val),D,E,S,H
        gD=2*E.T@(E@D-self.M)@Rproj
        cross_deriv=(self.V.T@E)[None,:,:]*self.kernel(c,True)
        gD-=2*np.matmul(cross_deriv.transpose(0,2,1),self.NR).mean(0)
        student_deriv=(E.T@E)[None,:,:]*self.kernel(g,True)
        DRT=np.matmul(D,self.R.transpose(0,2,1))
        gD+=2*np.matmul(student_deriv,DRT).mean(0)
        gX=(gD-D*np.sum(gD*D,axis=1,keepdims=True))/norms
        if self.m:
            residual=Mres-H@S
            gS=-2*H.T@residual@self.Rbar
        else:gS=np.zeros((0,d))
        gradient=np.r_[gX.ravel(),gS.ravel()]
        return float(val/self.target),gradient/self.target
    def optimize(self,D,S,maxiter=1200):
        x=np.r_[D.ravel(),S.ravel()]
        result=minimize(self.evaluate,x,jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=3e-12,gtol=2e-8,maxcor=25,maxls=35))
        val,D,E,S,H=self.evaluate(result.x,False)
        if self.m:
            _,_,S=np.linalg.svd(S,full_matrices=False)
            H=(self.M-E@D)@self.Rbar@S.T@np.linalg.inv(S@self.Rbar@S.T)
        return val,D,E,S,H,result
    def original_factors(self,D,S,V):
        if self.m:
            SR=S@self.Rbar
            invSR=solve(SR@S.T,SR,assume_a='pos')
            Rp=self.Rbar-SR.T@invSR
        else:Rp=self.Rbar
        c=np.matmul(self.NR,D.T)
        g=np.matmul(np.matmul(D,self.R),D.T)
        Kc=self.N@Rp@D.T+self.kernel(c).mean(0)
        Ks=D@Rp@D.T+self.kernel(g).mean(0)+self.ridge*np.eye(self.k)
        E=solve(Ks,(V@Kc).T,assume_a='pos').T
        H=(V@self.N-E@D)@invSR.T if self.m else np.zeros((V.shape[0],0))
        return E,H
'''
Path('/work/pooled_factor.py').write_text(code)
exec(code)
N=G['N']
V=S['fc1_w'].astype(float)*G['gam']
Qh=np.load('/work/output_metric.npz')['Qh']
Vw=Qh@V
rng=np.random.default_rng(28515)
_,_,directions=np.linalg.svd(Vw@N,full_matrices=False)
results=[]
for m in [0,2,4,6]:
    obj=PooledFactorization(N,Vw,G['Rpq'],coeff,m=m)
    print("split",m,"linear; objective tensor energy",obj.target,flush=True)
    best=None
    for run in range(4):
        D=spherical_centers(N,Vw,rng,k=16-m)
        L=directions[:m]
        if m==0 and run==0:
            # Verify derivatives using perturbations of weights, not network inputs.
            x=np.r_[D.ravel(),L.ravel()]
            f,grad=obj.evaluate(x)
            for idx in [0,127,800,1500]:
                dx=np.zeros_like(x);dx[idx]=1e-5
                numeric=(obj.evaluate(x+dx)[0]-obj.evaluate(x-dx)[0])/2e-5
                print("weight-objective gradient check",idx,grad[idx],numeric)
        val,D,Ew,L,Hw,res=obj.optimize(D,L)
        E,H=obj.original_factors(D,L,V)
        path=f'/work/pooled_m{m}_run{run}.npz'
        np.savez(path,D=D,E=E,L=L,H=H,value=val,m=m)
        if best is None or val<best[0]:best=(val,path)
        print("split",m,"run",run,"relative objective",val/obj.target,
              "iterations",res.nit,"converged",res.success,flush=True)
    results.append(best)
best=min(results)
np.savez('/work/pooled_best.npz',**dict(np.load(best[1])))
print("BEST POOLED FACTORIZATION",best)
