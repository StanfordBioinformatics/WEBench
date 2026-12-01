# WHY: Construct predetermined rank-32 analytic candidates using weights and
# input summary statistics only, before any behavioral measurements.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

f = np.load("/work/source_arrays.npz")
s = np.load("/work/summaries.npz")
W0, b, M, L = (f[k] for k in ["W","b","M","L"])
m, C, Cd = (s[k] for k in ["mean","covariance","decoder_covariance"])

# A robust decoder-correlated covariance, with empirical pixel scales.
v = .8*np.diag(C) + .2*np.diag(Cd)
v = np.maximum(v, 1e-5)
scale = np.sqrt(v/np.maximum(np.diag(Cd),1e-12))
Cprior = .8*(scale[:,None]*Cd*scale[None,:]) + .2*np.diag(v)
Cblend = .5*C + .5*Cprior
Cprior += 1e-6*np.eye(64)
Cblend += 1e-6*np.eye(64)

# Output metric: local Gaussian KL at reference log variance -2, using
# the global derivative bound 4 for the log-variance tanh.
G = M.T@M + (8/np.exp(2))*(L.T@L)
Hind = .25*(G + np.diag(np.diag(G)))

def halfspace_gram(cov):
    T = W0@cov@W0.T
    sd = np.sqrt(np.maximum(np.diag(T),1e-15))
    thresholds = (W0@m+b)/sd
    rho = np.clip(T/np.outer(sd,sd), -1, 1)
    A, B = thresholds[:,None], thresholds[None,:]
    p = ndtr(thresholds)
    out = np.outer(p,p)
    q, qw = leggauss(96)
    theta = np.arcsin(rho)
    for node, weight in zip(q,qw):
        t = theta*(node+1)/2
        sn, cs = np.sin(t), np.cos(t)
        out += theta*weight/2*np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
    np.fill_diagonal(out,p)
    return (out+out.T)/2

def gate_metric(cov):
    H = G*halfspace_gram(cov) + .1*np.diag(np.diag(G))
    return (H+H.T)/2

def roots(A):
    ev, E = np.linalg.eigh((A+A.T)/2)
    ev = np.maximum(ev, ev.max()*1e-12)
    return (E*np.sqrt(ev))@E.T, (E/np.sqrt(ev))@E.T

def factorize(name, cov, H, mean_constraint=False):
    S = cov+np.outer(m,m)
    hs, hi = roots(H)
    cs, ci = roots(S)
    F = hs@W0@cs
    if mean_constraint:
        # Preserve W m exactly, with one column of the allowed rank.
        q = hs@W0@m
        q /= np.linalg.norm(q)
        r = q@F
        F = F - np.outer(q,r)
        u, z, vt = np.linalg.svd(F,full_matrices=False)
        U = hi@np.column_stack([q,u[:,:31]*np.sqrt(z[:31])])
        V = np.row_stack([r,np.sqrt(z[:31,None])*vt[:31]])@ci
    else:
        u,z,vt = np.linalg.svd(F,full_matrices=False)
        U = hi@(u[:,:32]*np.sqrt(z[:32]))
        V = (np.sqrt(z[:32,None])*vt[:32])@ci
    # Rebalance factors without changing their product.
    q, r = np.linalg.qr(U,mode="reduced")
    u,z,vt = np.linalg.svd(r@V,full_matrices=False)
    U = (q@u)*np.sqrt(z)
    V = np.sqrt(z[:,None])*vt
    np.savez("/work/"+name+".npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-W0
    h_ref=gate_metric(Cprior)
    print(name, "weight error", np.linalg.norm(E),
          "mean preservation error", np.linalg.norm(E@m),
          "prior sensitivity proxy", np.trace(h_ref@E@(Cprior+np.outer(m,m))@E.T),
          "blend sensitivity proxy", np.trace(h_ref@E@(Cblend+np.outer(m,m))@E.T))

u,z,vt = np.linalg.svd(W0,full_matrices=False)
np.savez("/work/svd.npz",U=(u[:,:32]*np.sqrt(z[:32])).astype(np.float64),
         V=(np.sqrt(z[:32,None])*vt[:32]).astype(np.float64))
factorize("input", Cblend, np.eye(128))
factorize("head", Cblend, Hind)
factorize("gate", Cblend, gate_metric(Cblend))
factorize("gate_mean", Cblend, gate_metric(Cblend), True)
factorize("prior_gate_mean", Cprior, gate_metric(Cprior), True)
np.savez("/work/design_metrics.npz", Cprior=Cprior, Cblend=Cblend, G=G,
         Hind=Hind, Hgate=gate_metric(Cblend), Hprior=gate_metric(Cprior))
Path("/work/designs.txt").write_text("\n".join(
    ["svd","input","head","gate","gate_mean","prior_gate_mean"]))
