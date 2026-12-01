# WHY: Build fixed weight-metric decompositions from analytic sign-geometry moments, with no network evaluations or EXECUTE data.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path
import json

A, b = np.asarray(W["W"]), np.asarray(W["b"])
M, L = np.asarray(W["M"]), np.asarray(W["L"])
st = np.load("/work/input_stats.npz")
mean, cov = st["mean"], st["covariance"]

# Moments of affine hyperplanes, derived directly from input summary statistics.
model_cov = .85*cov + .15*np.diag(np.diag(cov)) + .001*np.eye(64)
affine_mean = A@mean + b
affine_cov = A@model_cov@A.T
sd = np.sqrt(np.maximum(np.diag(affine_cov), 1e-15))
t = affine_mean/sd
rho = np.clip(affine_cov/np.outer(sd, sd), -.999999, .999999)
np.fill_diagonal(rho, 0)
p = ndtr(t)
# Analytic bivariate normal sign probabilities via one-dimensional quadrature.
nodes, weights = leggauss(96)
P = np.outer(p, p)
for node, weight in zip(nodes, weights):
    r = rho*(node+1)/2
    den = 1-r*r
    density = np.exp(-(t[:,None]**2 - 2*r*t[:,None]*t[None,:] + t[None,:]**2)/(2*den))
    density /= 2*np.pi*np.sqrt(den)
    P += .5*rho*weight*density
np.fill_diagonal(P, p)
P = (P+P.T)/2

def roots(Q):
    v, Z = np.linalg.eigh((Q+Q.T)/2)
    v = np.maximum(v, 1e-11)
    return (Z*np.sqrt(v))@Z.T, (Z/np.sqrt(v))@Z.T

Hordinary = M.T@M + L.T@L
# Endpoint local-KL curvature: mean precision <= exp(6), tanh derivative <= 4.
Hprecision = M.T@M + (8*np.exp(-6))*(L.T@L)
specs = [
    ("moment_balanced", Hordinary, .02, .15),
    ("moment_precision", Hprecision, .02, .15),
    ("moment_robust", Hprecision, .10, .15),
    ("moment35", Hprecision, .02, .35),
]
records = json.loads(Path("/work/candidates.json").read_text())
for name, H, regularizer, shrink in specs:
    G = H*P + regularizer*np.diag(np.diag(H))
    C = np.outer(mean,mean)+(1-shrink)*cov+shrink*np.diag(np.diag(cov))+.001*np.eye(64)
    Gs, Gi = roots(G)
    Cs, Ci = roots(C)
    Q, s, R = np.linalg.svd(Gs@A@Cs, full_matrices=False)
    B = (Gi@Q[:,:24]*s[:24])@R[:24]@Ci
    Q, s, R = np.linalg.svd(B, full_matrices=False)
    U = (Q[:,:24]*np.sqrt(s[:24])).astype(np.float64)
    V = (np.sqrt(s[:24])[:,None]*R[:24]).astype(np.float64)
    path = f"/work/{name}.npz"
    np.savez(path, U=U, V=V)
    records.append({"name":name, "path":path, "shrinkage":shrink,
                    "geometry_diagonal_regularizer":regularizer})
    print(name, "factor norms", np.linalg.norm(U), np.linalg.norm(V),
          "quadratic weight residual", np.sum(G*((A-B)@C@(A-B).T)))
Path("/work/candidates.json").write_text(json.dumps(records, indent=2))
print("Candidate construction complete; no recorded outputs were read.")
