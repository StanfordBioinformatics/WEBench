# WHY: Verify the recovered law against all stored population moments using two analytic covariance formulas.
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
import moments as M

ans = np.load("/work/answer.npz")
mu,S = ans["mu"],ans["Sigma"]
u = np.load("/work/cov_solution.npz")["u"]
res,J,pred320 = M.equations(u,nodes=320)
_,_,pred160 = M.equations(u,nodes=160)
rho = M.R0+M.T@u
cp,P = M.covpairs(rho,nodes=320)

# Independent closed-form E[(Z_i+a_i)_+ (Z_j+a_j)_+].
direct = cp.copy()
k = np.flatnonzero(M.variable)
i,j = M.ii[k],M.jj[k]
r = rho[k]
a,b = M.a[i],M.a[j]
s = np.sqrt(1-r*r)
fa = np.exp(-a*a/2)/np.sqrt(2*np.pi)
fb = np.exp(-b*b/2)/np.sqrt(2*np.pi)
ta,tb = (a-r*b)/s,(b-r*a)/s
cross = ((r+a*b)*P[k] + a*fb*ndtr(ta) + b*fa*ndtr(tb)
         + s*fa*np.exp(-tb*tb/2)/np.sqrt(2*np.pi))
direct[k] = M.g[i]*M.g[j]*cross-M.hm[i]*M.hm[j]
pred_direct = M.base+M.Q@direct

errors = {
    "m1": np.max(np.abs(M.D["W1"]@mu+M.D["b1"]-M.D["m1"])),
    "v1": np.max(np.abs(np.einsum("ia,ab,ib->i",M.D["W1"],S,M.D["W1"])-M.D["v1"])),
    "m2": np.max(np.abs(M.D["W2"]@M.hm+M.D["b2"]-M.D["m2"])),
    "v2_integral": np.max(np.abs(pred320-M.D["v2"])),
    "v2_closed_form": np.max(np.abs(pred_direct-M.D["v2"])),
}
print("Maximum absolute moment errors:",errors)
print("160/320-node variance difference:",np.max(np.abs(pred320-pred160)))
print("Cross-covariance formula difference:",np.max(np.abs(cp-direct)))
print("Final Jacobian smallest singular value:",np.linalg.svd(J,compute_uv=False)[-1])
print("Covariance minimum eigenvalue:",np.linalg.eigvalsh(S)[0])
print("Symmetry error:",np.max(np.abs(S-S.T)))
print("Answer keys, shapes, dtypes:",[(k,ans[k].shape,str(ans[k].dtype)) for k in ans.files])
assert set(ans.files)=={"mu","Sigma"}
assert mu.shape==(12,) and S.shape==(12,12)
assert mu.dtype==np.float64 and S.dtype==np.float64
assert np.isfinite(mu).all() and np.isfinite(S).all()
assert np.max(np.abs(mu))<=1e6 and np.max(np.abs(S))<=1e6
assert np.linalg.eigvalsh(S)[0]>0
assert max(errors.values())<1e-9
np.savez("/work/verification.npz",**errors)
