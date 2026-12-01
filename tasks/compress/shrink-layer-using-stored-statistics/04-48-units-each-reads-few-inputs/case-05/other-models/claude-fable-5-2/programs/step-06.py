# WHY: prepare input batches drawn from the recovered law N(mu, Sigma) to be run ONLY through EXECUTE (source vs candidate) as a sanity check of the analytic prediction. Nothing is run through any network here.
import numpy as np
law = np.load('/work/law.npz')
mu, Sig = law['mu'], law['Sigma']
L = np.linalg.cholesky(Sig)
rng = np.random.default_rng(20261128)
X = mu[None,:] + rng.standard_normal((40*8,12))@L.T
for k in range(40):
    np.save('/work/in_%02d.npy'%k, X[8*k:8*(k+1)])
np.save('/work/in_all.npy', X)
print('saved 40 batches of 8 inputs; max |x| =', np.abs(X).max())
print('sample mean - mu (max abs):', np.abs(X.mean(0)-mu).max())
a = np.load('/work/answer.npz')
print({k:(a[k].shape, a[k].dtype, bool(np.all(np.isfinite(a[k]))), float(np.abs(a[k]).max())) for k in a.files})
print('rank of U@V:', np.linalg.matrix_rank(a['U']@a['V']))
