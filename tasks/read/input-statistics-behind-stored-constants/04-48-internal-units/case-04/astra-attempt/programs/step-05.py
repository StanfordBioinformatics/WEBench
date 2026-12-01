# WHY: Final validation of the recovered law against every supplied population moment and quadrature refinement.
import sys
import numpy as np
sys.path.insert(0,"/work")
from moment_solver import MomentSystem

w = np.load("/work/source_arrays.npz")
ans = np.load("/work/answer.npz")
mu,Sigma = ans["mu"],ans["Sigma"]
t = np.load("/work/solved_barrier.npz")["t"]
s96 = MomentSystem(96)
s256 = MomentSystem(256)
f96,J96 = s96.evaluate(t)
f256,J256 = s256.evaluate(t)
sv = np.linalg.svd(J256,compute_uv=False)
correlations = s256.r0+s256.Dr@t
print("Mean residual m1:",np.max(np.abs(w["W1"]@mu+w["b1"]-w["m1"])))
print("Variance residual v1:",np.max(np.abs(
    np.einsum("ia,ab,ib->i",w["W1"],Sigma,w["W1"])-w["v1"])))
print("Mean residual m2:",np.max(np.abs(s256.meanres)))
print("Variance residual v2, 256-point quadrature:",np.max(np.abs(f256*s256.scale)))
print("96 vs 256 quadrature variance difference:",np.max(np.abs((f96-f256)*s256.scale)))
print("Final Jacobian rank / singular-value range:",
      np.linalg.matrix_rank(J256),sv[0],sv[-1])
print("Nonfixed correlation range:",
      correlations[~s256.fixed].min(),correlations[~s256.fixed].max())
print("Symmetry error:",np.max(np.abs(Sigma-Sigma.T)))
print("Smallest covariance eigenvalue:",np.linalg.eigvalsh(Sigma)[0])
print("Finite / entry limit / dtype:",
      np.isfinite(mu).all() and np.isfinite(Sigma).all(),
      max(np.max(np.abs(mu)),np.max(np.abs(Sigma))),mu.dtype,Sigma.dtype)
dt = np.linalg.lstsq(J256,-f256,rcond=None)[0]
print("Local covariance correction indicated by refined moments:",
      np.max(np.abs(np.einsum("k,kab->ab",dt,s256.DS))))
np.set_printoptions(precision=12,linewidth=180)
print("mu =",mu)
print("Sigma =\n",Sigma)
