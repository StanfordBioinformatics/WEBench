# WHY: Convert the bounded moment inference into normalization weights and validate the transformation algebra without running a network.
import numpy as np
D = np.load("/work/source_arrays.npz")
R = np.load("/work/moment_posterior.npz")
F = np.load("/work/covariance_solution.npz")
M = np.load("/work/moments.npz")
C, m = M["C"], M["m"]
P = D["P"]
L, mpred = R["L"], R["mpred"]
answer = {k:np.array(D[k],dtype=np.float64,copy=True)
          for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
# x_hat = source_mu + L @ (x_new - mpred), hence z_hat = source_P @ L @ (x_new - mpred).
answer["mu"] = np.array(mpred,dtype=np.float64)
answer["P"] = np.array(P@L,dtype=np.float64)
for k,a in answer.items():
    assert a.shape == D[k].shape
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
for k in ("W1","b1","W2","b2","W3","b3"):
    assert np.array_equal(answer[k],D[k])
np.savez("/work/answer.npz",**answer)

# Compare calibration errors analytically from posterior moments, not from classifier behavior.
Abar, Vpred = R["Abar"],R["Vpred"]
def normalized_moment_risk(B,center):
    errmean = B@(mpred-center)
    E = (C+B@Vpred@B.T-B@Abar@C-C@Abar.T@B.T
         +np.outer(errmean,errmean))
    return np.trace(P@E@P.T)/12
Bcov = np.linalg.inv(F["A"])
print("Posterior-model per-coordinate squared calibration error:")
print("  covariance point inverse:",normalized_moment_risk(Bcov,m))
print("  submitted linear estimator:",normalized_moment_risk(L,mpred))
print("Normalization matrix identity residual:",np.max(np.abs(answer["P"]-P@L)))
print("All six learned-layer tensors unchanged.")
print("Submitted tensor shapes:",{k:a.shape for k,a in answer.items()})
print("Largest absolute submitted entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("Wrote /work/answer.npz; no network executions or accuracy tests performed.")
