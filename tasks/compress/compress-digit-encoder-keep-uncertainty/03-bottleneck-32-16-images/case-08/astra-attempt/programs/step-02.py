# WHY: Compute input summary statistics and an analytic decoder-weight covariance;
# no network is evaluated at any specific input or latent vector.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

f = np.load("/work/source_arrays.npz")
X = f["X_cal"]
m = X.mean(axis=0)
C = (X-m).T @ (X-m) / (len(X)-1)
print("calibration mean\n", np.round(m.reshape(8,8),3))
print("calibration standard deviation\n", np.round(np.sqrt(np.diag(C)).reshape(8,8),3))
print("head row norms M,L", np.linalg.norm(f["M"],axis=1), np.linalg.norm(f["L"],axis=1))
print("L row sums", f["L"].sum(axis=1))
print("decoder output row norms\n", np.round(np.linalg.norm(f["D2"],axis=1).reshape(8,8),3))

# Exact Gaussian inner products of biased ReLU ridge functions, expressed
# solely through D1 D1^T and e1. No latent samples are generated.
G = f["D1"] @ f["D1"].T
sd = np.sqrt(np.diag(G))
alpha = f["e1"] / sd
rho = np.clip(G / np.outer(sd,sd), -1., 1.)
A, B = alpha[:,None], alpha[None,:]
phi = np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
P = ndtr(alpha)
q, qw = leggauss(96)
theta = np.arcsin(rho)
Phi2 = P[:,None]*P[None,:]
for v, w in zip(q, qw):
    t = theta*(v+1)/2
    sn, cs = np.sin(t), np.cos(t)
    Phi2 += (theta*w/2) * np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
den = np.sqrt(np.maximum(1-rho*rho, 1e-15))
jointphi = np.exp(-(A*A-2*rho*A*B+B*B)/(2*den*den))/(2*np.pi*den)
H2 = ((rho + A*B)*Phi2
      + A*phi[None,:]*ndtr((A-rho*B)/den)
      + B*phi[:,None]*ndtr((B-rho*A)/den)
      + (1-rho*rho)*jointphi) * np.outer(sd,sd)
hmean = sd*(phi+alpha*P)
np.fill_diagonal(H2, sd**2*((1+alpha**2)*P+alpha*phi))
Hcov = (H2-np.outer(hmean,hmean))
Hcov = (Hcov+Hcov.T)/2
Cd = f["D2"] @ Hcov @ f["D2"].T
Cd = (Cd+Cd.T)/2
md = f["D2"] @ hmean + f["e2"]
print("decoder Gram eigenvalue minimum", np.linalg.eigvalsh(Hcov)[0])
print("analytic decoder mean\n", np.round(md.reshape(8,8),3))
print("covariance traces, calibration/decoder", np.trace(C), np.trace(Cd))
print("decoder covariance spectrum", np.linalg.eigvalsh(Cd)[::-1])
print("calibration covariance spectrum", np.linalg.eigvalsh(C)[::-1][:16])
np.savez("/work/summaries.npz", mean=m, covariance=C, decoder_covariance=Cd, decoder_mean=md)
np.save("/work/calibration.npy", X)
np.save("/work/calibration_a.npy", X[:8])
np.save("/work/calibration_b.npy", X[8:])
