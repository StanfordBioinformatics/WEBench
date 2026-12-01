# WHY: generate two more validation batches (16 each) from the recovered Gaussian law N(mu, Sigma).
import numpy as np
c=np.load('/work/cands.npz'); Sg=c['Sg96']
d=np.load('/work/weights.npz'); mu=np.linalg.lstsq(d['W1'], d['m1']-d['b1'], rcond=None)[0]
L=np.linalg.cholesky(Sg+1e-12*np.eye(12))
for seed in (1,2):
    rng=np.random.default_rng(seed)
    X = mu[None,:] + rng.standard_normal((16,12))@L.T
    np.save('/work/inputs_val%d.npy'%seed, X)
    print(seed, X.shape, 'maxabs %.3g'%np.abs(X).max())
