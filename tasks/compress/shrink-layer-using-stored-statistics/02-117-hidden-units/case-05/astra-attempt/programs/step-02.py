# WHY: Construct the population-optimal rank-12 second layer from analytic
# Gaussian/ReLU moments and supplied weights only. No individual input or
# activation is generated or evaluated.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/gaussian_law.npz")
A, Sigma = w["W1"], law["Sigma"]
std = np.abs(w["g1"])
c = w["be1"] / std
phi = np.exp(-0.5*c*c) / np.sqrt(2*np.pi)
Phi = ndtr(c)
mh = std * (phi + c*Phi)

R = (A @ Sigma @ A.T) / np.sqrt(np.outer(w["v1"], w["v1"]))
R *= np.outer(np.sign(w["g1"]), np.sign(w["g1"]))
R = np.clip((R + R.T)/2, -1, 1)
np.fill_diagonal(R, 1)
off = R[np.triu_indices(len(c), 1)]
print("Off-diagonal Gaussian correlation range:", off.min(), off.max())

def standard_relu_product(a, b, rho):
    # E[(Z+a)_+ (T+b)_+] for correlated standard Gaussian variables.
    pa = np.exp(-0.5*a*a) / np.sqrt(2*np.pi)
    pb = np.exp(-0.5*b*b) / np.sqrt(2*np.pi)
    if rho >= 1-1e-14:
        lo, hi = min(a,b), max(a,b)
        return (1+a*b)*ndtr(lo) + hi*np.exp(-0.5*lo*lo)/np.sqrt(2*np.pi)
    if rho <= -1+1e-14:
        if a+b <= 0:
            return 0.0
        p = ndtr(a)+ndtr(b)-1
        return (a*b-1)*p + b*pa + a*pb

    # Plackett's formula with rho=sin(theta): deterministic 1-D integration.
    def integrand(theta):
        s, q = np.sin(theta), np.cos(theta)
        exponent = -(a*a - 2*s*a*b + b*b)/(2*q*q)
        return np.exp(min(0.0, exponent))/(2*np.pi)
    integral, err = quad(integrand, 0.0, np.arcsin(rho),
                         epsabs=2e-13, epsrel=2e-12, limit=150)
    p = np.clip(ndtr(a)*ndtr(b) + integral, 0.0, 1.0)
    q = np.sqrt((1-rho)*(1+rho))
    term = q * pa * np.exp(-0.5*((b-rho*a)/q)**2)/np.sqrt(2*np.pi)
    result = ((a*b+rho)*p
              + b*pa*ndtr((b-rho*a)/q)
              + a*pb*ndtr((a-rho*b)/q) + term)
    return max(0.0, result)

n = len(c)
second = np.zeros((n,n))
for i in range(n):
    second[i,i] = std[i]**2 * ((1+c[i]**2)*Phi[i] + c[i]*phi[i])
    for j in range(i):
        second[i,j] = second[j,i] = (
            std[i]*std[j]*standard_relu_product(c[i], c[j], R[i,j]))
Ch = second - np.outer(mh,mh)
Ch = (Ch+Ch.T)/2
print("Hidden covariance eigenvalue range:", np.linalg.eigvalsh(Ch)[[0,-1]])

mean_z2 = w["W2"] @ mh + w["b2"]
cov_z2 = w["W2"] @ Ch @ w["W2"].T
mean_res = np.max(np.abs(mean_z2-w["m2"]))
var_res = np.max(np.abs(np.diag(cov_z2)-w["v2"])/w["v2"])
print("m2 maximum absolute consistency residual:", mean_res)
print("v2 maximum relative consistency residual:", var_res)
assert mean_res < 1e-7 and var_res < 1e-7

d = w["g2"]/np.sqrt(w["v2"])
Cy = d[:,None]*cov_z2*d[None,:]
Cy = (Cy+Cy.T)/2
ev, Q = np.linalg.eigh(Cy)
order = np.argsort(ev)[::-1]
ev, Q = ev[order], Q[:,order]
r = int(w["rank"][0])
Qr = Q[:,:r]
U = Qr / d[:,None]
V = Qr.T @ (d[:,None]*w["W2"])
b = w["b2"] + w["W2"] @ mh - U @ (V @ mh)
U, V, b = [np.asarray(t, dtype=np.float64) for t in (U,V,b)]
np.savez("/work/answer.npz", U=U, V=V, b=b)
np.savez("/work/analytic_moments.npz", mean_h=mh, covariance_h=Ch,
         covariance_y=Cy, eigenvalues_y=ev, correlation=R)

errmap = d[:,None]*(U @ V-w["W2"])
expected_error = np.trace(errmap @ Ch @ errmap.T)
print("Leading 20 output covariance eigenvalues:", ev[:20])
print("Total population output variance:", np.trace(Cy))
print("Population relative squared error:", expected_error/np.trace(Cy))
print("Gate:", float(w["gate"][0]))
print("Population output mean-change norm:",
      np.linalg.norm(d*(U @ (V @ mh)+b-mean_z2)))
print("Submission shapes:", U.shape, V.shape, b.shape)
print("Submission maximum entry magnitude:",
      max(np.max(np.abs(t)) for t in (U,V,b)))
