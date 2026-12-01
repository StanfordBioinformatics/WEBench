# WHY: Solve weight-derived Gaussian moment equations for the hidden input covariance; no behavioral examples or network executions are used.
import numpy as np, sys, time
from scipy.optimize import least_squares
sys.path.insert(0,"/work")
from gaussian_moments import GaussianMoments
d = dict(np.load("/work/source_weights.npz"))
setup = np.load("/work/moment_setup.npz")
gm = GaussianMoments(d, setup["S0"], order=96)
t0 = np.zeros(78)
start = time.time()
result = least_squares(gm.fun, t0, jac=gm.jac, method="trf",
                       ftol=2e-13, xtol=2e-13, gtol=2e-13,
                       max_nfev=300, verbose=1)
Sigma = gm.sigma(result.x)
res = gm.fun(result.x)
print("elapsed seconds:", time.time()-start)
print("status:", result.message, "evaluations:", result.nfev)
print("moment residual norm/max:", np.linalg.norm(res), np.max(np.abs(res)))
print("first/second relative residual max:", np.max(np.abs(res[:48])), np.max(np.abs(res[48:])))
print("recovered covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("final Jacobian extreme singular values:", np.linalg.svd(gm.jac(result.x),compute_uv=False)[[0,-1]])
np.savez("/work/recovered_law.npz", Sigma=Sigma, mu=setup["mu"], t=result.x,
         residual=res, H=gm.covariance(Sigma), mh=gm.mean)
