# WHY: prepare input batches for EXECUTE: samples x ~ N(mu, Sigma) from the recovered law (row 0 of batch 0 is mu itself, where h must equal relu(be1)); no network is run here
import numpy as np
mu = np.load('/work/mu.npy'); Sigma = np.load('/work/Sigma.npy')
Lc = np.linalg.cholesky(Sigma)
rng = np.random.default_rng(12345)
X = mu[None, :] + rng.standard_normal((96, 12)) @ Lc.T
X[0] = mu
for k in range(12):
    np.save('/work/xb%d.npy' % k, X[8 * k: 8 * (k + 1)])
np.save('/work/X_all.npy', X)
print(X.shape, np.abs(X).max())
print("batch 0:\n", np.round(X[:8], 4))
