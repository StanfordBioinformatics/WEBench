# WHY: Independently verify all population moments, quadrature accuracy, conditioning, and saved tensor properties.
import sys
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
sys.path.insert(0,"/work")
from moment_solver import MomentEquations
from cholesky_solver import CholeskyMoments
ans=np.load("/work/answer.npz")
mu,S=ans["mu"],ans["Sigma"]
A=W["W1"]
print("m1 maximum absolute error",np.max(np.abs(A@mu+W["b1"]-W["m1"])))
vv=np.einsum("ia,ab,ib->i",A,S,A)
print("v1 maximum relative error",np.max(np.abs(vv/W["v1"]-1)))
g=W["g1"]
a=W["be1"]/g
phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
Phi=ndtr(a)
eh=g*(phi+a*Phi)
hv=g*g*((1+a*a)*Phi+a*phi-(phi+a*Phi)**2)
print("m2 maximum absolute error",np.max(np.abs(W["W2"]@eh+W["b2"]-W["m2"])))
T=A/np.sqrt(W["v1"])[:,None]
R=np.clip(T@S@T.T,-1,1)
H=np.diag(hv)
max_quad_error=0.
# Price's theorem gives Cov(ReLU(U+a),ReLU(V+b)) as this one-dimensional integral.
for i in range(48):
    for j in range(i+1,48):
        rho=float(R[i,j])
        aa,bb=float(a[i]),float(a[j])
        def integrand(theta):
            st=np.sin(theta)
            exponent=-.25*((aa-bb)**2/(1-st)+(aa+bb)**2/(1+st))
            return (rho-st)*np.exp(exponent)/(2*np.pi)
        integral,err=quad(integrand,0.,np.arcsin(rho),
                          epsabs=2e-13,epsrel=2e-13,limit=200)
        max_quad_error=max(max_quad_error,err)
        H[i,j]=H[j,i]=g[i]*g[j]*(rho*Phi[i]*Phi[j]+integral)
v2=np.einsum("ia,ab,ib->i",W["W2"],H,W["W2"],optimize=True)
print("independent v2 maximum absolute error",np.max(np.abs(v2-W["v2"])))
print("independent v2 maximum relative error",np.max(np.abs(v2/W["v2"]-1)))
print("maximum adaptive quadrature error estimate",max_quad_error)
x=np.load("/work/cholesky_solution.npz")["x"]
c128,c512=CholeskyMoments(128),CholeskyMoments(512)
r128,J=c128.evaluate(x)
r512=c512.evaluate(x,False)
print("128-vs-512 residual discrepancy",np.max(np.abs(r128-r512)))
print("512-node maximum relative moment residual",np.max(np.abs(r512)))
sv=np.linalg.svd(J,compute_uv=False)
print("moment Jacobian rank",np.linalg.matrix_rank(J),"smallest singular value",sv[-1])
print("symmetry error",np.max(np.abs(S-S.T)))
print("minimum covariance eigenvalue",np.linalg.eigvalsh(S)[0])
print("schema",[(k,ans[k].shape,str(ans[k].dtype)) for k in ans.files])
print("finite and bounded",all(np.all(np.isfinite(ans[k])) and np.max(np.abs(ans[k]))<=1e6 for k in ans.files))
saved=np.load("/work/supplied_weights.npz")
print("all supplied arrays unchanged",all(np.array_equal(W[k],saved[k]) for k in W))
print("mu",mu)
