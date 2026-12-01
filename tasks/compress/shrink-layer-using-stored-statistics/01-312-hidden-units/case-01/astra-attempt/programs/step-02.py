# WHY: Compute Gaussian population moments analytically, then construct the population-error-optimal rank-12 spectral truncation using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.special import roots_legendre

law = np.load("/work/recovered_law.npz")
mu, Sigma = law["mu"], law["Sigma"]
A = np.asarray(W["W1"])
scale1 = W["g1"] / np.sqrt(W["v1"])
T = scale1[:,None] * A
pre_mean = W["be1"] + scale1 * (A @ mu + W["b1"] - W["m1"])
pre_cov = T @ Sigma @ T.T
sd = np.sqrt(np.diag(pre_cov))
t = pre_mean / sd
rho = np.clip(pre_cov / np.outer(sd,sd), -1., 1.)
phi = np.exp(-0.5*t*t) / np.sqrt(2*np.pi)
Phi = ndtr(t)
hidden_mean = sd*phi + pre_mean*Phi
hidden_second_diag = (sd**2+pre_mean**2)*Phi + sd*pre_mean*phi

ii,jj = np.triu_indices(len(t), 1)
r = rho[ii,jj]
a,bb = t[ii],t[jj]
print("Off-diagonal correlation range:", r.min(), r.max())

def analytic_covariance(nquad):
    nodes, weights = roots_legendre(nquad)
    theta = np.arcsin(r)
    integral = np.zeros_like(r)
    for node, weight in zip(nodes,weights):
        u = 0.5*theta*(node+1.)
        sin_u = np.sin(u)
        cos_sq = np.cos(u)**2
        exponent = -(a*a+bb*bb-2*a*bb*sin_u)/(2*cos_sq)
        integral += weight*np.exp(exponent)
    cdf = ndtr(a)*ndtr(bb) + theta*integral/(4*np.pi)
    cdf = np.clip(cdf, np.maximum(0.,ndtr(a)+ndtr(bb)-1.),
                  np.minimum(ndtr(a),ndtr(bb)))
    one_minus = 1-r*r
    root = np.sqrt(one_minus)
    density = np.exp(-(a*a+bb*bb-2*r*a*bb)/(2*one_minus))/(2*np.pi*root)
    cross = sd[ii]*sd[jj]*(
        (r+a*bb)*cdf
        + a*phi[jj]*ndtr((a-r*bb)/root)
        + bb*phi[ii]*ndtr((bb-r*a)/root)
        + one_minus*density
    )
    C = np.empty((len(t),len(t)),dtype=np.float64)
    C[ii,jj] = C[jj,ii] = cross-hidden_mean[ii]*hidden_mean[jj]
    np.fill_diagonal(C, hidden_second_diag-hidden_mean**2)
    return C

C96 = analytic_covariance(96)
C = analytic_covariance(192)
print("Quadrature convergence max absolute difference:", np.max(np.abs(C-C96)))
print("Hidden covariance eigenvalue range:", np.linalg.eigvalsh(C)[[0,-1]])
source_mean = W["W2"] @ hidden_mean + W["b2"]
source_cov = W["W2"] @ C @ W["W2"].T
print("Second-layer mean max residual:", np.max(np.abs(source_mean-W["m2"])))
print("Second-layer variance max relative residual:",
      np.max(np.abs(np.diag(source_cov)-W["v2"])/W["v2"]))

d = W["g2"] / np.sqrt(W["v2"])
F = d[:,None]*W["W2"]
S = F @ C @ F.T
S = 0.5*(S+S.T)
evals, Qall = np.linalg.eigh(S)
order = np.argsort(evals)[::-1]
evals, Qall = evals[order], Qall[:,order]
rank = int(W["rank"][0])
Q = Qall[:,:rank]
U = Q / d[:,None]
V = Q.T @ F
b = W["b2"] + W["W2"] @ hidden_mean - U @ (V @ hidden_mean)
np.savez("/work/answer.npz",
         U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),
         b=np.asarray(b,dtype=np.float64))
np.savez("/work/analytic_moments.npz",
         hidden_mean=hidden_mean, hidden_cov=C,
         output_cov=S, eigenvalues=evals)
print("Output covariance leading 20 eigenvalues:", evals[:20])
print("Population relative squared error:", np.sum(evals[rank:])/np.sum(evals))
print("Gate:", W["gate"][0])
print("Submitted parameter max magnitudes:", *(np.max(np.abs(p)) for p in [U,V,b]))
