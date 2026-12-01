# WHY: Compute analytic Gaussian ReLU moments and the population-optimal weighted rank-12 layer, using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/gaussian_parameters.npz")
mu, Sigma = law["mu"], law["Sigma"]
W1, W2 = w["W1"], w["W2"]
s1 = w["g1"] / np.sqrt(w["v1"])
pre_mean = s1 * (W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
pre_cov = (s1[:,None] * W1) @ Sigma @ (s1[:,None] * W1).T
pre_cov = (pre_cov + pre_cov.T) / 2
sd = np.sqrt(np.diag(pre_cov))
alpha = pre_mean / sd
phi = np.exp(-0.5 * alpha**2) / np.sqrt(2*np.pi)
Phi = ndtr(alpha)
hidden_mean = sd * phi + pre_mean * Phi
second = np.zeros((78,78))
np.fill_diagonal(second, (sd**2 + pre_mean**2)*Phi + pre_mean*sd*phi)

max_quad_error = 0.0
max_abs_corr = 0.0
for i in range(78):
    for j in range(i):
        a, b = alpha[i], alpha[j]
        rho = float(np.clip(pre_cov[i,j]/(sd[i]*sd[j]), -1, 1))
        max_abs_corr = max(max_abs_corr, abs(rho))
        one_minus_r2 = (1-rho)*(1+rho)
        if one_minus_r2 <= 0:
            raise RuntimeError("An exactly singular pair requires a limiting formula.")
        sr = np.sqrt(one_minus_r2)
        # Plackett's identity with rho = sin(theta), a deterministic moment integral.
        def integrand(theta):
            t = np.sin(theta)
            c2 = np.cos(theta)**2
            exponent = -(a*a - 2*a*b*t + b*b)/(2*c2)
            return np.exp(exponent)/(2*np.pi)
        delta, err = quad(integrand, 0.0, np.arcsin(rho),
                          epsabs=2e-14, epsrel=2e-13, limit=160)
        max_quad_error = max(max_quad_error, err)
        p2 = float(np.clip(Phi[i]*Phi[j] + delta,
                           max(0.0, Phi[i]+Phi[j]-1.0), min(Phi[i],Phi[j])))
        pdf2 = np.exp(-(a*a - 2*rho*a*b + b*b)/(2*one_minus_r2))/(2*np.pi*sr)
        moment = ((a*b + rho)*p2
                  + a*phi[j]*ndtr((a-rho*b)/sr)
                  + b*phi[i]*ndtr((b-rho*a)/sr)
                  + one_minus_r2*pdf2)
        second[i,j] = second[j,i] = sd[i]*sd[j]*moment

C = second - np.outer(hidden_mean, hidden_mean)
C = (C+C.T)/2
scale2 = w["g2"]/np.sqrt(w["v2"])
B = scale2[:,None]*W2
S = B @ C @ B.T
S = (S+S.T)/2
evals, evecs = np.linalg.eigh(S)
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:,order]
r = int(w["rank"][0])
P = evecs[:,:r]

# The effective output map is P P^T B; no covariance inversion is needed.
U = P / scale2[:,None]
V = P.T @ B
bias = w["b2"] + (W2-U@V) @ hidden_mean
np.savez("/work/answer.npz", U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64), b=np.asarray(bias,dtype=np.float64))
np.savez("/work/analytic_moments.npz", hidden_mean=hidden_mean,
         hidden_cov=C, output_cov=S, eigenvalues=evals)

expected_m2 = W2 @ hidden_mean + w["b2"]
expected_v2 = np.diag(W2 @ C @ W2.T)
print("Maximum pairwise |correlation|:", max_abs_corr)
print("Maximum quadrature error estimate:", max_quad_error)
print("Hidden covariance smallest eigenvalues:", np.linalg.eigvalsh(C)[:8])
print("Maximum m2 absolute discrepancy:", np.max(np.abs(expected_m2-w["m2"])))
print("Maximum v2 relative discrepancy:", np.max(np.abs(expected_v2/w["v2"]-1)))
print("Output covariance eigenvalues (first 20):", evals[:20])
print("Total centred output variance:", np.trace(S))
print("Rank-12 population relative squared error:", evals[r:].sum()/evals.sum())
print("Gate:", w["gate"][0])
print("Submitted shapes:", U.shape, V.shape, bias.shape)
print("Maximum absolute entries:", np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(bias)))
