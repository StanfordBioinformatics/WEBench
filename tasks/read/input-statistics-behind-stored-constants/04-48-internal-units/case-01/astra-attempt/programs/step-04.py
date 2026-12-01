# WHY: Solve the Gaussian covariance moment equations, not a mismatch to network evaluations.
import sys, time
sys.path.insert(0, "/work")
import numpy as np
from scipy.optimize import least_squares
from law_equations import Equations, gaussian_relu_cov

eq = Equations()
scale = np.maximum(eq.target, 0.05)

# A tangent extension keeps trial steps numerically defined outside the valid
# pair-correlation interval. Only the final positive-definite law is admissible.
class Objective:
    def __init__(self):
        self.last_x = None
        self.calls = 0
    def evaluate(self, x):
        if self.last_x is not None and np.array_equal(x, self.last_x):
            return
        raw = eq.R @ x
        clipped = np.clip(raw, -1+1e-10, 1-1e-10)
        c, dc = gaussian_relu_cov(clipped, eq.a, eq.b, n=96)
        c += (raw-clipped)*dc
        self.f = (eq.base + eq.M @ c - eq.target)/scale
        self.J = ((eq.M*dc) @ eq.R)/scale[:, None]
        self.last_x = x.copy()
        self.calls += 1
    def fun(self, x):
        self.evaluate(x)
        return self.f
    def jac(self, x):
        self.evaluate(x)
        return self.J

obj = Objective()
start = time.time()
result = least_squares(obj.fun, np.zeros(len(eq.ki)), jac=obj.jac,
                       bounds=(-np.ones(len(eq.ki)), np.ones(len(eq.ki))),
                       x_scale="jac", ftol=2e-13, xtol=2e-13, gtol=2e-13,
                       max_nfev=500, verbose=1)
S = eq.covariance(result.x)
np.savez("/work/moment_solution.npz", x=result.x, mu=eq.mu, Sigma=S,
         residual=obj.fun(result.x), optimality=result.optimality)
print("Elapsed seconds:", time.time()-start)
print("Termination:", result.message)
print("Evaluations:", result.nfev, result.njev)
print("Scaled residual max/norm:", np.max(np.abs(result.fun)), np.linalg.norm(result.fun))
print("Raw variance residual max:", np.max(np.abs(result.fun*scale)))
print("Standardized covariance eigenvalues:", np.linalg.eigvalsh(eq.standardized_covariance(result.x)))
print("Sigma eigenvalues:", np.linalg.eigvalsh(S))
print("Largest absolute cross-group pair correlation:", np.max(np.abs(eq.R @ result.x)))
print("Sigma:")
np.set_printoptions(precision=9, suppress=True, linewidth=160)
print(S)
