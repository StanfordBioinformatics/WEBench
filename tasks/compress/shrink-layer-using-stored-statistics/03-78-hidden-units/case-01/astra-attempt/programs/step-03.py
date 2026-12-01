# WHY: Compute Gaussian ReLU covariance analytically using Price's theorem,
# then obtain the population-optimal rank-12 layer by a weighted eigendecomposition.
# This uses only supplied weights and their inferred population moments.
import numpy as np
from scipy.special import ndtr, roots_legendre
w = np.load("/work/source_weights.npz")
mom = np.load("/work/gaussian_moments.npz")
R, alpha, sd = mom["R"], mom["alpha"], mom["pre_sd"]
ii,jj = np.triu_indices(len(alpha),1)
rho = np.clip(R[ii,jj], -1.0, 1.0)
angle = np.arcsin(rho)
aa,bb = alpha[ii],alpha[jj]
def analytic_covariance(n):
    nodes,weights = roots_legendre(n)
    theta = 0.5*angle[:,None]*(nodes[None,:]+1.0)
    t = np.sin(theta)
    exponent = -(aa[:,None]+bb[:,None])**2/(4.0*(1.0+t)) \
               -(aa[:,None]-bb[:,None])**2/(4.0*(1.0-t))
    correction = angle/(4.0*np.pi) * (
        ((rho[:,None]-t)*np.exp(exponent)) @ weights
    )
    entries = sd[ii]*sd[jj]*(rho*ndtr(aa)*ndtr(bb)+correction)
    C = np.diag(mom["hvar"])
    C[ii,jj] = entries
    C[jj,ii] = entries
    return C
C96 = analytic_covariance(96)
C192 = analytic_covariance(192)
C = analytic_covariance(384)
print("quadrature covariance max difference, 96 -> 192:",
      np.max(np.abs(C192-C96)))
print("quadrature covariance max difference, 192 -> 384:",
      np.max(np.abs(C-C192)))
print("hidden covariance eigenvalue range:",
      np.linalg.eigvalsh(C)[[0,-1]])
zvar = np.einsum("ij,jk,ik->i", w["W2"], C, w["W2"])
print("second-layer variance max absolute discrepancy:",
      np.max(np.abs(zvar-w["v2"])))
print("second-layer variance max relative discrepancy:",
      np.max(np.abs(zvar-w["v2"])/w["v2"]))
D = w["g2"]/np.sqrt(w["v2"])
A = D[:,None]*w["W2"]
Cy = A @ C @ A.T
Cy = (Cy+Cy.T)/2.0
ev,Q = np.linalg.eigh(Cy)
order = np.argsort(ev)[::-1]
ev,Q = ev[order],Q[:,order]
r = int(w["rank"][0])
L = Q[:,:r]
U = L/D[:,None]
V = L.T @ A
b = w["b2"] + w["W2"]@mom["hmean"] - U@(V@mom["hmean"])
np.savez("/work/answer.npz", U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64), b=np.asarray(b,dtype=np.float64))
np.savez("/work/analytic_covariance.npz", C=C, Cy=Cy, eigvals=ev, eigvecs=Q)
print("top 20 output covariance eigenvalues:", ev[:20])
print("total population output variance:", np.trace(Cy))
print("population relative squared error:", ev[r:].sum()/ev.sum())
print("gate:", float(w["gate"][0]))
print("largest submitted magnitude:", max(np.abs(U).max(),np.abs(V).max(),np.abs(b).max()))
print("mean-preservation discrepancy:",
      np.max(np.abs(U@(V@mom["hmean"])+b-(w["W2"]@mom["hmean"]+w["b2"]))))
