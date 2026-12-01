# WHY: inspect the provided weight arrays (shapes, ranges, conditioning) and check weight-only consistency relations (m1 vs W1 mu + b1, m2 vs analytic E[h]) before designing the compression. No network is run on any input.
import numpy as np, os
from scipy.special import erfc
try:
    W
    print("W type:", type(W))
except NameError:
    print("W not defined; listing /work:", os.listdir('/work'))
    raise
keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
print(keys)
A = {k: np.array(W[k]) for k in keys}
for k in keys:
    a = A[k]
    print(f"{k:5s} shape={a.shape} dtype={a.dtype} min={a.min():.6g} max={a.max():.6g} mean={a.mean():.6g}")
print("rank:", A['rank'], "gate:", A['gate'])
W1,b1,m1,v1,g1,be1 = [A[k] for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [A[k] for k in ['W2','b2','m2','v2','g2','be2']]
print("sv W1:", np.linalg.svd(W1, compute_uv=False))
sv2 = np.linalg.svd(W2, compute_uv=False)
print("sv W2:", sv2)
print("plain-SVD tail energy fraction of W2 at rank 12:", (sv2[12:]**2).sum()/(sv2**2).sum())
# mu by least squares between weight tensors
mu, res, rk, _ = np.linalg.lstsq(W1, m1-b1, rcond=None)
print("mu:", mu)
print("max |W1 mu + b1 - m1|:", np.abs(W1@mu+b1-m1).max(), " scale:", np.abs(m1).max())
print("g1 signs: neg count", (g1<0).sum(), " min|g1|", np.abs(g1).min(), "max|g1|", np.abs(g1).max())
print("be1 range", be1.min(), be1.max())
a = np.abs(g1); t = -be1/a
print("thresholds t = -be1/|g1| range:", t.min(), t.max())
Qf = lambda x: 0.5*erfc(x/np.sqrt(2))
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
Eh = a*(phi(t) - t*Qf(t))
print("E[h] range:", Eh.min(), Eh.max())
r = W2@Eh + b2 - m2
print("max |W2 E[h] + b2 - m2|:", np.abs(r).max(), " scale:", np.abs(m2).max())
print("g2: min|g2|", np.abs(g2).min(), "max|g2|", np.abs(g2).max(), " v2 range", v2.min(), v2.max(), " v1 range", v1.min(), v1.max())
print("row norms W1:", np.linalg.norm(W1,axis=1).min(), np.linalg.norm(W1,axis=1).max())
