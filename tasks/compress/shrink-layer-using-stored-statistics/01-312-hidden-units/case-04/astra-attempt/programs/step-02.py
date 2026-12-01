# WHY: Compute Gaussian ReLU population moments analytically from weights,
# then solve the population rank-constrained approximation by eigendecomposition.
# No input samples or network evaluations are used.
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss

law = np.load("/work/law.npz")
mu, Sigma = law["mu"], law["Sigma"]
A = W["W1"]
k = W["g1"] / np.sqrt(W["v1"])
pre_cov = (k[:,None] * (A @ Sigma @ A.T)) * k[None,:]
sd = np.sqrt(np.diag(pre_cov))
pre_mean = W["be1"] + k * (A @ mu + W["b1"] - W["m1"])
t = pre_mean / sd
R = np.clip(pre_cov / np.outer(sd,sd), -1.0, 1.0)
phi = np.exp(-0.5*t*t) / np.sqrt(2*np.pi)
Phi = ndtr(t)
mh = sd * (phi + t*Phi)
ii,jj = np.triu_indices(len(sd),1)
rho = R[ii,jj]
aa,bb = t[ii],t[jj]
print("Off-diagonal correlations:", rho.min(), rho.max())
print("Standardized shifts:", t.min(), t.max())

def bvn_cdf(order):
    nodes, weights = leggauss(order)
    theta_end = np.arcsin(rho)
    integral = np.empty(len(rho))
    for lo in range(0,len(rho),2048):
        hi = min(lo+2048,len(rho))
        theta = theta_end[lo:hi,None] * (nodes[None,:]+1)/2
        ss = np.sin(theta)
        cc2 = np.cos(theta)**2
        a,b = aa[lo:hi,None],bb[lo:hi,None]
        exponent = -(a*a + b*b - 2*a*b*ss)/(2*cc2)
        integral[lo:hi] = (np.exp(np.minimum(exponent,0)) @ weights
                           * theta_end[lo:hi]/(4*np.pi))
    return ndtr(aa)*ndtr(bb) + integral

cdf128 = bvn_cdf(128)
cdf256 = bvn_cdf(256)
print("CDF quadrature convergence, max difference:",
      np.max(np.abs(cdf256-cdf128)))
q = np.sqrt(1-rho*rho)
pair_moment = (
    (rho+aa*bb)*cdf256
    + aa*phi[jj]*ndtr((aa-rho*bb)/q)
    + bb*phi[ii]*ndtr((bb-rho*aa)/q)
    + q/(2*np.pi)*np.exp(-(aa*aa+bb*bb-2*rho*aa*bb)/(2*q*q))
) * sd[ii]*sd[jj]
C = np.empty_like(R)
C[ii,jj] = pair_moment - mh[ii]*mh[jj]
C[jj,ii] = C[ii,jj]
C[np.diag_indices_from(C)] = sd**2*((1+t*t)*Phi+t*phi)-mh**2
print("Hidden covariance smallest eigenvalues:", eigh(C,eigvals_only=True)[:5])
mean_z2 = W["W2"] @ mh + W["b2"]
var_z2 = np.einsum("ij,ij->i", W["W2"] @ C, W["W2"])
print("m2 relative consistency:",
      np.linalg.norm(mean_z2-W["m2"])/np.linalg.norm(W["m2"]))
print("v2 relative consistency:",
      np.linalg.norm(var_z2-W["v2"])/np.linalg.norm(W["v2"]))
print("v2 maximum relative discrepancy:",
      np.max(np.abs(var_z2-W["v2"])/W["v2"]))

D = W["g2"]/np.sqrt(W["v2"])
B = (D[:,None]*W["W2"]) @ C @ (D[:,None]*W["W2"]).T
B = (B+B.T)/2
ev, P = eigh(B)
P = P[:,-12:][:,::-1]
U = P / D[:,None]
V = P.T @ (D[:,None]*W["W2"])
b = W["b2"] + (W["W2"]-U@V) @ mh
np.savez("/work/answer.npz", U=U.astype(np.float64),
         V=V.astype(np.float64), b=b.astype(np.float64))
np.savez("/work/moments.npz", mean=mh, covariance=C,
         output_covariance=B, eigenvalues=ev)
print("Total output variance:", np.trace(B))
print("Top output covariance eigenvalues:", ev[::-1][:20])
print("Analytic population relative squared error:", np.sum(ev[:-12])/np.sum(ev))
print("Gate:", W["gate"])
print("Factor/bias maximum magnitudes:",
      np.max(np.abs(U)),np.max(np.abs(V)),np.max(np.abs(b)))
