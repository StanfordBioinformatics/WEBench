# WHY: Compute analytic population activation covariance and the optimal rank-12 output-subspace error from weights alone.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
w = np.load("/work/source_weights.npz")
law = np.load("/work/law.npz")
s = np.abs(w["g1"])
a = w["be1"]/s
phi = np.exp(-a*a/2)/np.sqrt(2*np.pi)
Phi = ndtr(a)
eh = law["eh"]
R = np.clip(law["R"], -1, 1)
ii,jj = np.triu_indices(312,1)
rho = R[ii,jj]
aa,bb = a[ii],a[jj]
theta = np.arcsin(rho)
def covariance(order):
    nodes,weights = leggauss(order)
    integ = np.zeros_like(rho)
    for node,weight in zip(nodes,weights):
        t = theta*(node+1)/2
        sn,cs = np.sin(t),np.cos(t)
        exponent = -(aa*aa+bb*bb-2*aa*bb*sn)/(2*cs*cs)
        integ += weight*np.exp(exponent)
    p = Phi[ii]*Phi[jj] + theta*integ/(4*np.pi)
    p = np.clip(p, 0, np.minimum(Phi[ii],Phi[jj]))
    sr = np.sqrt(1-rho*rho)
    joint = ((aa*bb+rho)*p
             + aa*phi[jj]*ndtr((aa-rho*bb)/sr)
             + bb*phi[ii]*ndtr((bb-rho*aa)/sr)
             + sr/(2*np.pi)*np.exp(-(aa*aa+bb*bb-2*rho*aa*bb)/(2*sr*sr)))
    values = s[ii]*s[jj]*joint - eh[ii]*eh[jj]
    C = np.diag(law["eh2"]-eh*eh)
    C[ii,jj] = C[jj,ii] = values
    return C
C64 = covariance(64)
C = covariance(128)
print("64/128 quadrature maximum covariance difference:", np.max(np.abs(C-C64)))
print("activation covariance smallest eigenvalues:", np.linalg.eigvalsh(C)[:8])
z2var = np.einsum("ij,ij->i", w["W2"]@C,w["W2"])
print("z2 variance max relative discrepancy:", np.max(np.abs(z2var/w["v2"]-1)))
D = w["g2"]/np.sqrt(w["v2"])
A = D[:,None]*w["W2"]
Cy = A@C@A.T
Cy = (Cy+Cy.T)/2
evals,Q = np.linalg.eigh(Cy)
order = np.argsort(evals)[::-1]
evals,Q = evals[order],Q[:,order]
r = int(w["rank"][0])
print("output covariance eigenvalues:", evals)
print("population rank-12 relative squared error:", evals[r:].sum()/evals.sum())
print("gate:", w["gate"][0])
print("output total variance:", evals.sum(), "from constants:", (w["g2"]**2).sum())
np.savez("/work/moments.npz", C=C, Cy=Cy, eigenvalues=evals, eigenvectors=Q)
