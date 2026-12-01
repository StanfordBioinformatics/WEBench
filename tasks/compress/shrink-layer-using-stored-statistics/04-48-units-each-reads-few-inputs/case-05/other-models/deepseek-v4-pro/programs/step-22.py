# WHY: Test speed and accuracy of multivariate_normal.cdf for rho close to 1, and also test alternative using scipy.special.owens_t?
import numpy as np
from scipy.stats import multivariate_normal, norm
import time

a = 0.5
b = -0.3
rho = 0.9999
cov = [[1, rho], [rho, 1]]
t0 = time.time()
vals = []
for _ in range(100):
    val = multivariate_normal.cdf([-a, -b], mean=[0,0], cov=cov)
    vals.append(val)
t1 = time.time()
print("Time per 100 calls:", t1-t0)
print("Val:", np.mean(vals))
# Check if error occurs
print("Done")
