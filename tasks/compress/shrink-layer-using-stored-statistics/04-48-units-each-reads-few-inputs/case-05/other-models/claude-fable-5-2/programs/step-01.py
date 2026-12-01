# WHY: inspect the given arrays; recover mu from m1 = W1 mu + b1 (least squares between weight tensors); check m2 against the closed-form E[h] to confirm my reading of the normalisation constants. No network is run on any input.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=5, suppress=True, linewidth=220)
print(type(W))
keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, 'min', float(a.min()), 'max', float(a.max()), 'finite', bool(np.all(np.isfinite(a))))
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
print('rank', W['rank'], 'gate', W['gate'])

# mu from the first-layer means
mu, res, rk, sv = np.linalg.lstsq(W1, m1-b1, rcond=None)
print('mu', mu)
print('mu-equation relative residual', np.linalg.norm(W1@mu-(m1-b1))/np.linalg.norm(m1-b1), 'rank', rk)
print('sing. values W1', sv)

# closed-form mean of h_i = relu(a_i), a_i ~ N(be1_i, g1_i^2)
s = np.abs(g1); al = be1/s
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
mh = s*(al*ndtr(al)+phi(al))
m2_model = W2@mh+b2
print('m2 check: max abs diff', np.max(np.abs(m2_model-m2)), ' rel (norm)', np.linalg.norm(m2_model-m2)/np.linalg.norm(m2))
print('g1', g1)
print('be1', be1)
print('alpha=be1/|g1|', al)
print('v1', v1)
print('|g2| min/max', np.abs(g2).min(), np.abs(g2).max())
print('v2 min/max', v2.min(), v2.max())
print('g2/sqrt(v2) abs min/max', np.abs(g2/np.sqrt(v2)).min(), np.abs(g2/np.sqrt(v2)).max())
print('sing. values W2', np.linalg.svd(W2, compute_uv=False))
# cosines between rows of W1 (weight-only quantity)
Wn = W1/np.linalg.norm(W1,axis=1,keepdims=True)
cs = Wn@Wn.T; np.fill_diagonal(cs,0)
print('max |cos| between rows of W1', np.abs(cs).max())
