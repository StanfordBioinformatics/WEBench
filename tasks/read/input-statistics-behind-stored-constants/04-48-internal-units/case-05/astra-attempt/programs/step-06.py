# WHY: Numerically solve exact population-moment identities using a positive-definite covariance parameterization.
import sys, time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,"/work")
from cholesky_solver import CholeskyMoments
c=CholeskyMoments(128)
x0=c.encode(c.eq.S0)
class Cached:
    def __init__(self):
        self.x=None
        self.calls=0
    def update(self,x):
        if self.x is None or not np.array_equal(x,self.x):
            self.x=x.copy()
            self.r,self.J=c.evaluate(x)
            self.calls+=1
            if self.calls%20==0:
                print("evaluation",self.calls,"residual norm",np.linalg.norm(self.r),flush=True)
    def fun(self,x):
        self.update(x); return self.r
    def jac(self,x):
        self.update(x); return self.J
cache=Cached()
t=time.time()
result=least_squares(cache.fun,x0,jac=cache.jac,method="trf",x_scale="jac",
                     ftol=1e-13,xtol=1e-13,gtol=1e-12,max_nfev=600,verbose=1)
L,S=c.decode(result.x)
r,J=c.evaluate(result.x)
print("elapsed seconds",time.time()-t)
print("termination",result.message)
print("evaluations",result.nfev)
print("residual norm",np.linalg.norm(r))
print("first-layer max relative error",np.max(np.abs(r[:48])))
print("second-layer max relative error",np.max(np.abs(r[48:])))
print("covariance eigenvalues",np.linalg.eigvalsh(S))
print("Sigma",S)
np.savez("/work/cholesky_solution.npz",x=result.x,Sigma=S,residual=r)
mu=np.load("/work/cov_setup.npz")["mu"]
np.savez("/work/answer.npz",mu=np.asarray(mu,dtype=np.float64),
         Sigma=np.asarray((S+S.T)/2,dtype=np.float64))
