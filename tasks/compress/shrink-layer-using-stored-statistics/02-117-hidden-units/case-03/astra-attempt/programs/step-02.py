# WHY: Recover Gaussian summary statistics from weight equations, evaluate
# analytic Gaussian ReLU moments, and construct the population-optimal
# rank-12 affine approximation under the output's squared-error metric.
# This does not evaluate the network on any individual input.
import numpy as np
from scipy.special import ndtr

w = np.load("/work/source_weights.npz")
A = w["W1"]
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
sol = np.linalg.lstsq(Q, w["v1"], rcond=None)[0]
Sigma = np.zeros((d,d))
for value, (i,j) in zip(sol, pairs):
    Sigma[i,j] = Sigma[j,i] = value
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("v1 equation relative residual:",
      np.linalg.norm(Q @ sol - w["v1"]) / np.linalg.norm(w["v1"]))

# The normalized Gaussian preactivations have mean be1 and standard
# deviation abs(g1). Their correlations follow from Sigma.
K = A @ Sigma @ A.T
R = K / np.sqrt(np.outer(w["v1"], w["v1"]))
R *= np.sign(np.outer(w["g1"], w["g1"]))
R = np.clip((R + R.T) / 2, -1, 1)
np.fill_diagonal(R, 1)
s = np.abs(w["g1"])
a = w["be1"] / s
phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
Phi = ndtr(a)
mean_h = s * (phi + a*Phi)
second_diag = s*s*((1+a*a)*Phi+a*phi)
ii,jj = np.triu_indices(len(s), 1)
aa,bb,rr = a[ii],a[jj],R[ii,jj]
print("off-diagonal correlation range:", rr.min(), rr.max())
print("m2 analytic relative discrepancy:",
      np.linalg.norm(w["W2"] @ mean_h + w["b2"] - w["m2"])
      / np.linalg.norm(w["m2"]))

def hidden_covariance(order):
    # Plackett's formula for the bivariate Gaussian CDF, integrated
    # deterministically after the substitution correlation = sin(theta).
    nodes, weights = np.polynomial.legendre.leggauss(order)
    regular = np.abs(rr) < 1 - 1e-13
    ar,br,r = aa[regular],bb[regular],rr[regular]
    angle = np.arcsin(r)
    theta = angle[:,None] * (nodes[None,:]+1)/2
    sn,cs = np.sin(theta),np.cos(theta)
    exponent = -(ar[:,None]**2 - 2*ar[:,None]*br[:,None]*sn
                 + br[:,None]**2) / (2*cs*cs)
    probability = ndtr(ar)*ndtr(br) + (
        angle/(4*np.pi) * (np.exp(exponent) @ weights))
    st = np.sqrt(1-r*r)
    pa = np.exp(-ar*ar/2)/np.sqrt(2*np.pi)
    pb = np.exp(-br*br/2)/np.sqrt(2*np.pi)
    cross = np.empty_like(rr)
    cross[regular] = (
        (ar*br+r)*probability
        + ar*pb*ndtr((ar-r*br)/st)
        + br*pa*ndtr((br-r*ar)/st)
        + st/(2*np.pi)*np.exp(-(ar*ar-2*r*ar*br+br*br)/(2*st*st))
    )
    positive = (~regular) & (rr > 0)
    lo = np.minimum(aa[positive],bb[positive])
    hi = np.maximum(aa[positive],bb[positive])
    cross[positive] = ((1+aa[positive]*bb[positive])*ndtr(lo)
                      + hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi))
    negative = (~regular) & (rr < 0)
    an,bn = aa[negative],bb[negative]
    cross[negative] = np.where(
        an+bn > 0,
        (an*bn-1)*(ndtr(an)+ndtr(bn)-1)
        + bn*np.exp(-an*an/2)/np.sqrt(2*np.pi)
        + an*np.exp(-bn*bn/2)/np.sqrt(2*np.pi),
        0.0)
    second = np.diag(second_diag)
    second[ii,jj] = s[ii]*s[jj]*cross
    second[jj,ii] = second[ii,jj]
    return second - np.outer(mean_h,mean_h)

C96 = hidden_covariance(96)
C = hidden_covariance(192)
print("quadrature refinement max covariance change:",
      np.max(np.abs(C-C96)))
print("hidden covariance minimum eigenvalue:", np.linalg.eigvalsh(C)[0])

W2 = w["W2"]
calculated_v2 = np.einsum("ij,jk,ik->i", W2,C,W2)
print("v2 analytic maximum relative discrepancy:",
      np.max(np.abs(calculated_v2/w["v2"]-1)))

D = w["g2"] / np.sqrt(w["v2"])
B = D[:,None]*W2
S = B @ C @ B.T
S = (S+S.T)/2
eigenvalues, eigenvectors = np.linalg.eigh(S)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:,order]
r = int(w["rank"][0])
P = eigenvectors[:,:r]
U = P / D[:,None]
V = P.T @ B
b = w["b2"] + W2 @ mean_h - U @ (V @ mean_h)
np.savez("/work/answer.npz",
         U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),
         b=np.asarray(b,dtype=np.float64))
np.savez("/work/analytic_moments.npz",
         Sigma=Sigma, mean_h=mean_h, C=C, D=D,
         eigenvalues=eigenvalues, eigenvectors=eigenvectors)
ratio = np.sum(eigenvalues[r:])/np.sum(eigenvalues)
print("output covariance leading 20 eigenvalues:", eigenvalues[:20])
print("analytic population relative squared error:", ratio)
print("gate:", float(w["gate"][0]))
print("output variance total / normalization prediction:",
      np.trace(S), np.sum(w["g2"]**2))
print("largest absolute submitted entries:",
      np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(b)))
