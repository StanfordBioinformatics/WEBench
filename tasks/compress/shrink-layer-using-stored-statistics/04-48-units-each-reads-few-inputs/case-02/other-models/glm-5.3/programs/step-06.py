# WHY: rebuild the final answer (same design); recompute mu exactly from m1 = W1 mu + b1.
import numpy as np
d=np.load('/work/weights.npz'); c=np.load('/work/cands.npz')
W1,b1,m1 = d['W1'],d['b1'],d['m1']
W2,b2,g2,v2 = d['W2'],d['b2'],d['g2'],d['v2']
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
W2b, Eh, M96, Sg96 = c['W2b'], c['Eh'], c['M96'], c['Sg96']
P,S,Q = np.linalg.svd(W2b)
U = P[:,:12]*S[:12]; V = Q[:12,:]
print('factorization err:', np.abs(U@V - W2b).max())
b = b2 - (U@V - W2)@Eh
print('U maxabs %.4g  V maxabs %.4g  b maxabs %.4g'%(np.abs(U).max(),np.abs(V).max(),np.abs(b).max()))
print('all finite:', np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(b).all())
np.savez('/work/answer.npz', U=np.asarray(U,dtype=np.float64), V=np.asarray(V,dtype=np.float64), b=np.asarray(b,dtype=np.float64))
tot=(g2**2).sum(); D=U@V-W2
print('predicted population relative error: %.5f  (gate 0.05016)'%(
      float(((g2**2/v2)*np.einsum('jk,kl,jl->j',D,M96,D)).sum()/tot)))
rng=np.random.default_rng(0)
L=np.linalg.cholesky(Sg96+1e-12*np.eye(12))
X = mu[None,:] + rng.standard_normal((16,12))@L.T
np.save('/work/inputs_val.npy', X)
print('val inputs', X.shape, 'maxabs %.3g'%np.abs(X).max())
