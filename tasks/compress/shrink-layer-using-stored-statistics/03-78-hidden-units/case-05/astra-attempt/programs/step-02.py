# WHY: Compute population moments from weights via Gaussian identities, then construct
# the optimal rank-12 affine approximation for the resulting quadratic weight objective.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/law.npz")
A, Sigma = w["W1"], law["Sigma"]
g, beta = w["g1"], w["be1"]
pre_cov = A @ Sigma @ A.T
pre_cov *= (g / np.sqrt(w["v1"]))[:,None]
pre_cov *= (g / np.sqrt(w["v1"]))[None,:]
sd = np.sqrt(np.diag(pre_cov))
rho = pre_cov / sd[:,None] / sd[None,:]
rho = np.clip((rho + rho.T)*0.5, -1.0, 1.0)

t = beta / sd
phi = np.exp(-0.5*t*t)/np.sqrt(2*np.pi)
Phi = ndtr(t)
mh = sd*phi + beta*Phi
second = np.empty((len(g),len(g)))
np.fill_diagonal(second, (sd*sd+beta*beta)*Phi + beta*sd*phi)
max_quad_err = 0.0
for i in range(len(g)):
    for j in range(i):
        r = float(rho[i,j])
        a, b = float(t[i]), float(t[j])
        # Plackett's identity, integrated over correlation rather than input examples.
        def integrand(theta):
            st, ct = np.sin(theta), np.cos(theta)
            exponent = -(a*a - 2*a*b*st + b*b)/(2*ct*ct)
            return np.exp(exponent)/(2*np.pi)
        integral, err = quad(integrand, 0.0, np.arcsin(r),
                             epsabs=2e-13, epsrel=2e-13, limit=200)
        max_quad_err = max(max_quad_err, err)
        cdf2 = Phi[i]*Phi[j] + integral
        q = max(1-r*r, 1e-30)
        rootq = np.sqrt(q)
        pdf2 = np.exp(-(a*a-2*r*a*b+b*b)/(2*q))/(2*np.pi*rootq)
        e = ((r+a*b)*cdf2
             + a*phi[j]*ndtr((a-r*b)/rootq)
             + b*phi[i]*ndtr((b-r*a)/rootq)
             + q*pdf2)
        second[i,j] = second[j,i] = sd[i]*sd[j]*e
C = second - np.outer(mh,mh)
C = 0.5*(C+C.T)

W2, b2 = w["W2"], w["b2"]
mean2 = W2@mh + b2
cov2 = W2@C@W2.T
D = w["g2"]/np.sqrt(w["v2"])
T = D[:,None]*W2
K = T@C@T.T
K = 0.5*(K+K.T)
eig, P = np.linalg.eigh(K)
order = np.argsort(eig)[::-1]
eig, P = eig[order], P[:,order]
r = int(w["rank"][0])
Pr = P[:,:r]
U = Pr / D[:,None]
V = Pr.T @ T
bias = b2 + (W2-U@V)@mh
np.savez("/work/answer.npz",
         U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),
         b=np.asarray(bias,dtype=np.float64))
np.savez("/work/analytic_moments.npz", hidden_mean=mh, hidden_cov=C,
         output_cov=K, eigenvalues=eig, correlation=rho)
print("Maximum quadrature error estimate:", max_quad_err)
print("Hidden covariance eigenvalue range:", np.linalg.eigvalsh(C)[[0,-1]])
print("m2 maximum absolute consistency error:", np.max(np.abs(mean2-w["m2"])))
print("v2 maximum relative consistency error:",
      np.max(np.abs(np.diag(cov2)-w["v2"])/w["v2"]))
print("Leading 20 normalized-output covariance eigenvalues:", eig[:20])
print("Analytic total centered output energy:", np.trace(K))
print("Analytic residual energy:", eig[r:].sum())
print("Analytic population relative error:", eig[r:].sum()/np.trace(K))
print("Gate:", w["gate"][0])
print("Maximum submitted magnitudes:", np.max(np.abs(U)),
      np.max(np.abs(V)), np.max(np.abs(bias)))
