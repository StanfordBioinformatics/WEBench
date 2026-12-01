# WHY: Construct the rank-12 layer from analytic population covariance and verify its rank, mean, and expected error.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,"/work")
import moments as M
import spd_equations as E
R=np.load("/work/recovered_moments.npz")
D=M.D
# Independent initialization checks the recovered moment-equation solution.
alt=least_squares(E.equation,E.pack(np.eye(12)),
                  jac=lambda p:E.equation(p,True),x_scale="jac",
                  max_nfev=1500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
La=E.unpack(alt.x); Sa=La@La.T
print("independent-start moment residual",np.max(abs(E.equation(alt.x))))
print("independent-start covariance difference",np.linalg.norm(Sa-R["Sigma"]))
C=R["C"]; eh=R["eh"]
d=D["g2"]/np.sqrt(D["v2"])
M2=d[:,None]*D["W2"]
K=M2@C@M2.T
ev,P=np.linalg.eigh((K+K.T)/2)
P=P[:,-12:]
U=np.asarray(P/d[:,None],dtype=np.float64)
V=np.asarray(P.T@M2,dtype=np.float64)
b=np.asarray(D["m2"]-U@(V@eh),dtype=np.float64)
np.savez("/work/answer.npz",U=U,V=V,b=b)
Ew=d[:,None]*(U@V-D["W2"])
meanerr=d*((U@V-D["W2"])@eh+b-D["b2"])
numerator=np.einsum("ij,jk,ik->",Ew,C,Ew)+meanerr@meanerr
denominator=np.trace(K)
print("CONSTRUCTION: population relative squared error",numerator/denominator)
print("CONSTRUCTION: mean error norm",np.linalg.norm(meanerr))
print("CONSTRUCTION: spectral residual identity",numerator-ev[:-12].sum())
print("CONSTRUCTION: rank",np.linalg.matrix_rank(U@V))
for name,a in [("U",U),("V",V),("b",b)]:
    print(name,a.shape,a.dtype,"finite",np.all(np.isfinite(a)),"maxabs",np.max(abs(a)))
