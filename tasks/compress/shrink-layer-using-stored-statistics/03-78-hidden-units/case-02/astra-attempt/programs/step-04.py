# WHY: Construct the population-optimal rank-12 approximation from weight-derived covariance, with no example-based fitting.
import numpy as np
from scipy.linalg import eigh

w = np.load("/work/source_weights.npz")
hm = np.load("/work/hidden_moments.npz")
C, mh = hm["covariance"], hm["mean"]
r = int(w["rank"][0])
D = w["g2"] / np.sqrt(w["v2"])
A = D[:, None] * w["W2"]
K = A @ C @ A.T
K = (K+K.T)/2
lam, Q = eigh(K)
order = np.argsort(lam)[::-1]
lam, Q = lam[order], Q[:, order]
Qr = Q[:, :r]
U = Qr / D[:, None]
V = Qr.T @ A
b = w["b2"] + (w["W2"] - U@V) @ mh

E = D[:,None] * (U@V - w["W2"])
mse = np.trace(E @ C @ E.T)
ratio = mse/np.trace(K)
print("top 24 output covariance eigenvalues:", lam[:24])
print("population squared error:", mse)
print("population relative squared error:", ratio)
print("gate:", float(w["gate"][0]))
print("population margin:", float(w["gate"][0])-ratio)
print("mean residual:", np.max(np.abs(U@(V@mh)+b-w["m2"])))
for name, val in [("U",U),("V",V),("b",b)]:
    print(name, val.shape, val.dtype, "max magnitude", np.max(np.abs(val)))
np.savez("/work/answer.npz", U=U, V=V, b=b)
np.savez("/work/compression_analysis.npz", eigenvalues=lam, population_error=ratio,
         output_covariance=K)
