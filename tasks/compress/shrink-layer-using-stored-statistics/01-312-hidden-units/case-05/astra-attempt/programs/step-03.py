# WHY: Recover Gaussian mean/covariance from weight-only population-moment equations; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr
w = np.load("/work/source_weights.npz")
A = w["W1"]
mu = np.linalg.lstsq(A, w["m1"] - w["b1"], rcond=None)[0]
An = A / np.sqrt(w["v1"])[:, None]
ij = [(i,j) for i in range(12) for j in range(i,12)]
design = np.column_stack([An[:,i]*An[:,j]*(1 if i==j else 2) for i,j in ij])
coef, _, _, sv = np.linalg.lstsq(design, np.ones(312), rcond=None)
Sigma = np.zeros((12,12))
for c,(i,j) in zip(coef,ij):
    Sigma[i,j] = Sigma[j,i] = c
R = An @ Sigma @ An.T
R *= np.sign(w["g1"])[:,None] * np.sign(w["g1"])[None,:]
print("mean-equation max residual:", np.max(np.abs(A@mu+w["b1"]-w["m1"])))
print("variance-equation max relative residual:", np.max(np.abs(np.diag(R)-1)))
print("covariance-design condition:", sv[0]/sv[-1])
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
off = R[np.triu_indices(312,1)]
print("off-diagonal correlation range:", off.min(), off.max())
s = np.abs(w["g1"])
a = w["be1"]/s
phi = np.exp(-a*a/2)/np.sqrt(2*np.pi)
eh = s*phi + w["be1"]*ndtr(a)
eh2 = (s*s+w["be1"]**2)*ndtr(a) + s*w["be1"]*phi
print("second-layer mean consistency:", np.max(np.abs(w["W2"]@eh+w["b2"]-w["m2"])))
print("hidden marginal variance range:", (eh2-eh*eh).min(), (eh2-eh*eh).max())
np.savez("/work/law.npz", mu=mu, Sigma=Sigma, R=R, eh=eh, eh2=eh2)
