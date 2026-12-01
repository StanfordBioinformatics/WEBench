# WHY: Test speed of bivariate normal CDF using scipy.
import numpy as np
from scipy.stats import multivariate_normal
import time

# Test single evaluation
u, v, rho = 0.5, -0.3, 0.6
cov = np.array([[1, rho], [rho, 1]])
t0 = time.time()
for _ in range(1000):
    p = multivariate_normal.cdf([u, v], mean=[0,0], cov=cov)
t1 = time.time()
print("Time for 1000 calls:", t1-t0)
print("Result:", p)

# Also test using mvnun from scipy.stats.mvn
try:
    from scipy.stats import mvn
    # mvn.mvnun(lower, upper, means, cov, maxpts=2000, abseps=1e-8, releps=1e-8)
    lower = np.array([-np.inf, -np.inf])
    upper = np.array([u, v])
    means = np.array([0.0, 0.0])
    t0 = time.time()
    for _ in range(1000):
        p, info = mvn.mvnun(lower, upper, means, cov, maxpts=2000, abseps=1e-8, releps=1e-8)
    t1 = time.time()
    print("mvnun time for 1000 calls:", t1-t0)
    print("Result:", p)
except Exception as e:
    print("mvnun failed:", e)
