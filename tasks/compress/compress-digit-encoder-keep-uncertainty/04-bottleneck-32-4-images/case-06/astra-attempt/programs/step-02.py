# WHY: Compute analytic Gaussian/ReLU moments from decoder weights, plus supplied
# data summaries, to define weight-space compression metrics. No network is run.
import numpy as np
from scipy.special import ndtr
s = np.load("/work/source_arrays.npz")
A, c, B, f = s["D1"], s["e1"], s["D2"], s["e2"]
sd = np.linalg.norm(A, axis=1)
t = c / sd
phi = np.exp(-0.5*t*t) / np.sqrt(2*np.pi)
Phi = ndtr(t)
rho = (A @ A.T) / np.outer(sd, sd)
rho = np.clip(rho, -1, 1)

# Hermite expansion of relu(sd*Z+c), integrated against a Gaussian law.
# Covariance terms are analytic, not evaluations at particular latent vectors.
mean_h = sd * phi + c * Phi
cov_h = np.outer(sd*Phi, sd*Phi) * rho
coeff_prev = np.ones_like(t)       # normalized H_0(-t)
coeff_cur = -t                    # normalized H_1(-t)
rho_power = rho*rho
for n in range(2, 202):
    if n == 2:
        herm = coeff_prev
    elif n == 3:
        herm = coeff_cur
    else:
        m = n - 2
        herm = (-t/np.sqrt(m))*coeff_cur - np.sqrt((m-1)/m)*coeff_prev
        coeff_prev, coeff_cur = coeff_cur, herm
    q = sd * phi * herm / np.sqrt(n*(n-1))
    cov_h += np.outer(q,q) * rho_power
    rho_power *= rho
var_h = sd*sd*((1+t*t)*Phi + t*phi) - mean_h*mean_h
cov_h += np.diag(np.maximum(var_h-np.diag(cov_h), 0))
mean_x = B @ mean_h + f
cov_x = B @ cov_h @ B.T
second_x = cov_x + np.outer(mean_x, mean_x)

X = s["X_cal"]
cal_mean = X.mean(axis=0)
cal_second = X.T @ X / len(X)
cal_cov = cal_second - np.outer(cal_mean, cal_mean)

np.savez("/work/moments.npz", mean=mean_x, cov=cov_x, second=second_x,
         cal_mean=cal_mean, cal_cov=cal_cov, cal_second=cal_second)
print("Analytic decoder mean:\n", np.round(mean_x.reshape(8,8),3))
print("Analytic decoder standard deviations:\n", np.round(np.sqrt(np.diag(cov_x)).reshape(8,8),3))
print("Decoder covariance eigenvalues:", np.round(np.linalg.eigvalsh(cov_x)[::-1],5))
print("Moment traces:", np.trace(second_x), np.trace(cal_second))
print("Hidden covariance min eigenvalue:", np.linalg.eigvalsh(cov_h)[0])
print("Decoder moment min eigenvalue:", np.linalg.eigvalsh(second_x)[0])
Q = s["M"].T@s["M"] + s["L"].T@s["L"]
print("Output-metric diagonal range:", np.diag(Q).min(), np.diag(Q).max())
