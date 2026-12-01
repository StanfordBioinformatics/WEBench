# WHY: Find the optimal sigma^2 by minimizing the variance of the adjusted biases.
import numpy as np
from scipy.optimize import minimize_scalar

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms_sq = np.sum(fc2_w**2, axis=1)

def var_of_const(s):
    vals = fc2_b + 0.5 * s * norms_sq
    return np.var(vals)

# Search over s in [0.001, 10]
res = minimize_scalar(var_of_const, bounds=(1e-6, 10), method='bounded')
print(f"Optimal s: {res.x:.6f}, variance: {res.fun:.6f}")

# Also compute the linear regression slope
slope, intercept = np.polyfit(-0.5 * norms_sq, fc2_b, 1)
print(f"Regression slope: {slope:.6f}, intercept: {intercept:.6f}")
print(f"Variance at regression slope: {var_of_const(slope):.6f}")

# Compute the adjusted values at the optimal s
s_opt = res.x
vals = fc2_b + 0.5 * s_opt * norms_sq
print("Adjusted values:")
for i in range(20):
    print(f"  {i}: {vals[i]:.6f}")
print(f"Mean: {np.mean(vals):.6f}, Std: {np.std(vals):.6f}")
log_prior_20 = np.log(1/20)
const_est = np.mean(vals) - log_prior_20
print(f"Estimated const: {const_est:.6f}")

# Also check variance at s=1
print(f"Variance at s=1: {var_of_const(1):.6f}")
