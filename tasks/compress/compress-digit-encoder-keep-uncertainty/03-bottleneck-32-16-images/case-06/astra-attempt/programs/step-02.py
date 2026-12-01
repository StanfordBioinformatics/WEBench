# WHY: Build analytic low-rank decompositions using weights and calibration
# mean/covariance only. No network is evaluated on any individual input.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

z = np.load("/work/source_arrays.npz")
A, b, M, L = (z[k] for k in ["W", "b", "M", "L"])
X = z["X_cal"]
n = len(X)
mean = X.mean(axis=0)
cov = np.cov(X, rowvar=False)
# Fixed shrinkage protects against the small calibration sample.
Sigma = 0.5 * cov + 0.5 * np.diag(np.diag(cov)) + 0.0005*np.eye(64)
C = Sigma + np.outer(mean, mean)

# Frozen-head metric; the smaller log-variance head receives a moderate weight.
S = M.T @ M + 0.25*(L.T @ L)
H_iid = 0.25*S + 0.25*np.diag(np.diag(S))

# Aggregate affine moments, expressly not per-image activations.
affine_mean = A @ mean + b
affine_cov = A @ Sigma @ A.T
sd = np.sqrt(np.maximum(np.diag(affine_cov), 1e-15))
t = affine_mean/sd
p = ndtr(t)
rho = np.clip(affine_cov / np.outer(sd, sd), -0.999999, 0.999999)

# Analytic Gaussian orthant probabilities, integrated in correlation space.
# These define a weight-space sensitivity metric, not sampled activations.
nodes, weights = leggauss(80)
P = np.outer(p, p)
aa, bb = t[:,None], t[None,:]
for node, weight in zip(nodes, weights):
    r = rho*(node+1)/2
    integrand = np.exp(-(aa*aa-2*aa*bb*r+bb*bb)/(2*(1-r*r))) / np.sqrt(1-r*r)
    P += weight*rho*integrand/(4*np.pi)
np.fill_diagonal(P, p)
P = (P + P.T)/2
H_gate = S*P

def roots(B, floor=0):
    ev, Q = np.linalg.eigh((B+B.T)/2)
    ev = np.maximum(ev, floor)
    return (Q*np.sqrt(ev))@Q.T, (Q/np.sqrt(ev))@Q.T

Cs, Ci = roots(C, 1e-10)

def build(name, H, preserve_mean=False):
    H = H + max(np.trace(H)/len(H), 1e-12)*1e-4*np.eye(len(H))
    Hs, Hi = roots(H, 1e-12)
    B = Hs @ A @ Cs
    if preserve_mean:
        direction = Hs @ A @ mean
        q = direction/np.linalg.norm(direction)
        residual = B - np.outer(q, q @ B)
        left, sv, right = np.linalg.svd(residual, full_matrices=False)
        basis = np.column_stack([q, left[:, :31]])
        basis, _ = np.linalg.qr(basis)
        U = Hi @ basis
        V = basis.T @ B @ Ci
    else:
        left, sv, right = np.linalg.svd(B, full_matrices=False)
        U = (Hi @ left[:,:32])*np.sqrt(sv[:32])
        V = np.sqrt(sv[:32,None])*(right[:32] @ Ci)
    # Rebalance factors with a small SVD; this leaves their product unchanged.
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V.T)
    pu, ps, pv = np.linalg.svd(ru @ rv.T, full_matrices=False)
    U = (qu @ pu)*np.sqrt(ps)
    V = np.sqrt(ps[:,None])*(pv @ qv.T)
    np.savez("/work/"+name+".npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = A-U@V
    print(name,
          "input-metric residual", float(np.trace(E@C@E.T)),
          "head/gate residual", float(np.trace(H_gate@E@C@E.T)),
          "mean residual", float(np.linalg.norm(E@mean)))

u,s,v = np.linalg.svd(A, full_matrices=False)
np.savez("/work/plain_svd.npz", U=u[:,:32]*np.sqrt(s[:32]),
         V=np.sqrt(s[:32,None])*v[:32])
build("input_weighted", np.eye(128))
build("head_weighted", H_iid)
build("gate_weighted", H_gate)
build("mean_preserving", H_gate, preserve_mean=True)
np.savez("/work/design_moments.npz", mean=mean, Sigma=Sigma, C=C,
         H_gate=H_gate, H_iid=H_iid, gate_probability=p)
print("Aggregate gate-probability quantiles:", np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("Primary candidate: /work/mean_preserving.npz")
