# WHY: Recover Gaussian parameters using only weight/moment equations, and check
# analytic ReLU means against the supplied population means. No inputs are run.
import numpy as np
from scipy.special import ndtr
w = np.load("/work/source_weights.npz")
W1 = w["W1"]
d = W1.shape[1]
mu = np.linalg.lstsq(W1, w["m1"] - w["b1"], rcond=None)[0]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
M = np.column_stack([(1.0 if i == j else 2.0)*W1[:,i]*W1[:,j]
                     for i,j in pairs])
s = np.linalg.solve(M, w["v1"])
Sigma = np.zeros((d,d), dtype=np.float64)
for val,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = val
q = w["g1"]/np.sqrt(w["v1"])
S = (q[:,None]*W1) @ Sigma @ (q[:,None]*W1).T
# Include any numerical discrepancy in the stated first-layer centering.
hidden_pre_mean = q*(W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
hidden_pre_sd = np.sqrt(np.diag(S))
alpha = hidden_pre_mean/hidden_pre_sd
phi = np.exp(-0.5*alpha**2)/np.sqrt(2*np.pi)
hmean = hidden_pre_sd*phi + hidden_pre_mean*ndtr(alpha)
hsecond = (hidden_pre_sd**2+hidden_pre_mean**2)*ndtr(alpha) + hidden_pre_mean*hidden_pre_sd*phi
hvar = hsecond-hmean**2
R = S / hidden_pre_sd[:,None] / hidden_pre_sd[None,:]
print("mean equation max residual:", np.max(np.abs(W1@mu+w["b1"]-w["m1"])))
print("covariance equation condition:", np.linalg.cond(M))
print("covariance equation max residual:", np.max(np.abs(M@s-w["v1"])))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("off-diagonal correlations:", R[np.triu_indices(78,1)].min(), R[np.triu_indices(78,1)].max())
print("second-layer population mean discrepancy:",
      np.max(np.abs(w["W2"]@hmean+w["b2"]-w["m2"])))
print("standardized thresholds range:", alpha.min(), alpha.max())
np.savez("/work/gaussian_moments.npz", mu=mu, Sigma=Sigma, S=S, R=R,
         pre_mean=hidden_pre_mean, pre_sd=hidden_pre_sd, alpha=alpha,
         hmean=hmean, hvar=hvar)
