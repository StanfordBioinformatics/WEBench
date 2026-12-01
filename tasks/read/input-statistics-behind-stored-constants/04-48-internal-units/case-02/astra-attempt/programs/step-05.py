# WHY: Independently verify all population moments, numerical accuracy, and solution stability.
import sys, math
sys.path.insert(0,"/work")
import moments as M
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.optimize import least_squares

ans=np.load("/work/answer.npz")
sol=np.load("/work/solution.npz")
mu,S,q=ans["mu"],ans["Sigma"],sol["q"]
A,V=M.W["W1"],M.W["W2"]
C=A@S@A.T
R=C/np.sqrt(np.outer(M.W["v1"],M.W["v1"]))
r=np.clip(R[M.ii,M.jj],-1,1)

# Independent Price-theorem integral:
# Cov[(N1+a)+,(N2+b)+] =
# r Phi(a)Phi(b) + integral_0^asin(r) (r-sin(t))*exp(-Q(t)/2) dt/(2*pi).
cov_ref=np.empty(len(r))
errbounds=[]
for k,(rho,a,b) in enumerate(zip(r,M.a,M.b)):
    def integrand(theta):
        sn,cs=math.sin(theta),math.cos(theta)
        exponent=-0.5*(((a-sn*b)/cs)**2+b*b)
        return (rho-sn)*math.exp(exponent)/(2*math.pi)
    val,err=quad(integrand,0,math.asin(rho),epsabs=2e-13,epsrel=2e-13,limit=200)
    cov_ref[k]=rho*ndtr(a)*ndtr(b)+val
    errbounds.append(err)
cov_formula,_=M.pair_moments(r,M.a,M.b,order=256)
v2_ref=(V*V)@M.vh+M.coef@cov_ref
eh=M.g*M.e
print("independent pair-covariance discrepancy",np.max(np.abs(cov_ref-cov_formula)))
print("maximum quadrature error estimate",max(errbounds))
print("m1 maximum absolute residual",np.max(np.abs(A@mu+M.W["b1"]-M.W["m1"])))
print("v1 maximum absolute residual",np.max(np.abs(np.diag(C)-M.W["v1"])))
print("m2 maximum absolute residual",np.max(np.abs(V@eh+M.W["b2"]-M.W["m2"])))
print("v2 independent maximum absolute residual",np.max(np.abs(v2_ref-M.W["v2"])))
high=M.Model(order=256)
print("high-order scaled residual",np.max(np.abs(high.fun(q))))
sv=np.linalg.svd(high.jac(q),compute_uv=False)
print("solution Jacobian smallest/largest singular values",sv[-1],sv[0])

model=M.Model(order=96)
q0=0.02*np.cos(np.arange(len(q))*1.7)
other=least_squares(model.fun,q0,jac=model.jac,bounds=(-0.999999999,0.999999999),
                    xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=200)
print("second initialization evaluations",other.nfev)
print("second initialization residual",np.max(np.abs(other.fun)))
print("second solution maximum covariance difference",np.max(np.abs(M.sigma(other.x)-S)))
print("minimum covariance eigenvalue",np.linalg.eigvalsh(S)[0])
print("all supplied arrays unchanged",all(np.array_equal(W[k],M.W[k]) for k in W))
print("answer schema",[(k,ans[k].shape,str(ans[k].dtype)) for k in ans.files])
assert ans.files==["mu","Sigma"]
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(S))
assert np.max(np.abs(v2_ref-M.W["v2"]))<1e-10
assert np.linalg.eigvalsh(S)[0]>0
assert np.max(np.abs(M.sigma(other.x)-S))<1e-8
