# WHY: Construct a moment-based linear sensor correction and fold it into mu/P; preserve the classifier weights.
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np

S = np.load("/work/source.npz")
C = np.load("/work/source_cov.npy")
post = np.load("/work/sensor_posterior.npz")
params, w = post["params"], post["weights"]
pairs = S["planes"].astype(int)
mu = S["mu"]
N = len(w)

# A is linear in its twelve coefficients (g*cos(theta), g*sin(theta)).
basis = np.zeros((12,12,12))
coef = np.empty((N,12))
sensor_mean = np.empty((N,12))
for b,(i,j) in enumerate(pairs):
    basis[2*b,i,i] = basis[2*b,j,j] = 1.0
    basis[2*b+1,i,j] = -1.0
    basis[2*b+1,j,i] = 1.0
    theta,loggain,beta_i,beta_j = params[:,b,:].T
    a = np.exp(loggain)*np.cos(theta)
    d = np.exp(loggain)*np.sin(theta)
    coef[:,2*b] = a
    coef[:,2*b+1] = d
    sensor_mean[:,i] = a*mu[i]-d*mu[j]+beta_i
    sensor_mean[:,j] = d*mu[i]+a*mu[j]+beta_j

coef_mean = w@coef
coef_second = coef.T@(w[:,None]*coef)
A_mean = np.einsum("k,kij->ij",coef_mean,basis)
new_mean = w@sensor_mean
centered = sensor_mean-new_mean
mean_uncertainty = centered.T@(w[:,None]*centered)
within_cov = np.zeros((12,12))
for i in range(12):
    for j in range(12):
        within_cov += coef_second[i,j]*(basis[i]@C@basis[j].T)
predictive_cov = within_cov+mean_uncertainty
predictive_cov = (predictive_cov+predictive_cov.T)/2

# E[x | x'] approximated by its optimal affine predictor under the moment model.
cross_cov = C@A_mean.T
B = np.linalg.solve(predictive_cov,cross_cov.T).T
P_new = S["P"]@B
residual_cov = C-B@cross_cov.T
residual_cov = (residual_cov+residual_cov.T)/2

names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k: np.array(S[k],dtype=np.float64) for k in names}
answer["mu"] = np.asarray(new_mean,dtype=np.float64)
answer["P"] = np.asarray(P_new,dtype=np.float64)
for k,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/correction_summary.npz",A_mean=A_mean,new_mean=new_mean,
         predictive_cov=predictive_cov,B=B,residual_cov=residual_cov)

print("new mean",new_mean)
print("correction singular values",np.linalg.svd(B,compute_uv=False))
print("remaining standardized reconstruction uncertainty",
      np.linalg.eigvalsh(S["P"]@residual_cov@S["P"].T))
print("mean squared original-coordinate reconstruction error",np.trace(residual_cov))
print("unchanged classifier tensors",
      all(np.array_equal(answer[k],S[k]) for k in names if k not in ["mu","P"]))
print("maximum submitted absolute entry",max(np.abs(a).max() for a in answer.values()))
print("saved /work/answer.npz")
