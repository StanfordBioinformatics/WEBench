# WHY: Test the speed of computing bivariate normal CDF for 1128 pairs using scipy.
import numpy as np
from scipy.stats import multivariate_normal
import time

# Create random means and correlations
np.random.seed(0)
n_pairs = 1128
mu1 = np.random.randn(n_pairs) * 0.5
mu2 = np.random.randn(n_pairs) * 0.5
rho = np.random.uniform(-0.9, 0.9, n_pairs)

# Precompute the bivariate normal CDF for each pair
def compute_cdfs(mu1, mu2, rho):
    results = np.empty(n_pairs)
    for i in range(n_pairs):
        cov = [[1.0, rho[i]], [rho[i], 1.0]]
        mn = multivariate_normal(mean=[0.0, 0.0], cov=cov)
        results[i] = mn.cdf([mu1[i], mu2[i]])
    return results

t0 = time.time()
cdfs = compute_cdfs(mu1, mu2, rho)
t1 = time.time()
print("Time for 1128 CDFs:", t1 - t0)
print("Example results:", cdfs[:5])
