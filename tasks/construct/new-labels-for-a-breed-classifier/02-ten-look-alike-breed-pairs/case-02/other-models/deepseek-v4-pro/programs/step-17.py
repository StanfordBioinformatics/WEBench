# WHY: Estimate the scaling factor s such that b_i + 0.5 s ||w_i||^2 is roughly constant, under Sigma = s*I assumption.
import numpy as np
from scipy.optimize import minimize_scalar

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms_sq = np.sum(fc2_w**2, axis=1)

def var_of_const(s):
    vals = fc2_b + 0.5 * s * norms_sq
    return np.var(vals)

res = minimize_scalar(var_of_const, bounds=(0.1, 100), method='bounded')
s_opt = res.x
print(f"Optimal s: {s_opt:.4f}, variance: {res.fun:.6f}")
vals = fc2_b + 0.5 * s_opt * norms_sq
print("Values:", vals)
print("Mean:", np.mean(vals), "Std:", np.std(vals))
# The constant C would be such that b_i = -0.5 s ||w_i||^2 + log(1/20) + C
# So C = mean(vals) - log(1/20)
C_est = np.mean(vals) - np.log(1/20)
print("Estimated C:", C_est)
# Recover mu_i = s * w_i
mu_est = s_opt * fc2_w
print("Norms of mu_est:", np.linalg.norm(mu_est, axis=1))
