# WHY: Construct the covariance-weighted optimal rank-12 approximation from weights and analytic Gaussian moments.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np, sys
sys.path.insert(0,"/work")
from gaussian_moments import MomentEquations
w=np.load("/work/source_weights.npz")
q=np.load("/work/recovered_moments.npz")
m=MomentEquations(order=192)
C=m.cov(q["t"]); eh=m.eh
print("Quadrature refinement covariance max change",np.max(np.abs(C-q["C"])))
print("Refined v2 max relative residual",np.max(np.abs(m.fun_jac(q["t"])[0])))
scale=w["g2"]/np.sqrt(w["v2"])
A=scale[:,None]*w["W2"]
G=A@C@A.T
G=(G+G.T)/2
ev,P=np.linalg.eigh(G)
idx=np.argsort(ev)[::-1]
ev=ev[idx]; P=P[:,idx]
r=int(w["rank"][0])
Q=P[:,:r]
U=Q/scale[:,None]
V=Q.T@A
b=w["b2"]+(w["W2"]-U@V)@eh
np.savez("/work/answer.npz",U=U.astype(np.float64),V=V.astype(np.float64),b=b.astype(np.float64))
E=scale[:,None]*(U@V-w["W2"])
expected_error=np.trace(E@C@E.T)
expected_var=np.trace(G)
print("Output covariance eigenvalues",ev[:30])
print("Population numerator",expected_error)
print("Population denominator",expected_var,"vs sum g2^2",np.sum(w["g2"]**2))
print("Population relative error",expected_error/expected_var,"gate",float(w["gate"][0]))
print("Output mean residual norm",np.linalg.norm(scale*((U@V-w["W2"])@eh+b-w["b2"])))
print("Maximum entry magnitudes",*[float(np.max(np.abs(t))) for t in (U,V,b)])
print("Rank",np.linalg.matrix_rank(U@V))
np.savez("/work/design_summary.npz",C=C,eh=eh,eigenvalues=ev,population_error=expected_error/expected_var)
