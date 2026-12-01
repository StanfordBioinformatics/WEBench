# WHY: generate verification inputs for EXECUTE by sampling x ~ N(mu, Sigma) from the recovered law (random number generation only; no network is run here). 8 inputs per file so that source + candidate fit in one 16-sample pass.
import numpy as np
law = np.load('/work/law.npz'); Sig = law['Sigma']; mu = law['mu']
Lc = np.linalg.cholesky(Sig)
rng = np.random.default_rng(20261128)
X = mu[None,:] + rng.standard_normal((200,12))@Lc.T
np.save('/work/X_all.npy', X)
for k in range(25):
    np.save(f'/work/in_{k:02d}.npy', X[8*k:8*k+8])
print("saved 25 files of 8 inputs; |x| max:", np.abs(X).max())
print("sample mean dev from mu (max abs):", np.abs(X.mean(0)-mu).max())
