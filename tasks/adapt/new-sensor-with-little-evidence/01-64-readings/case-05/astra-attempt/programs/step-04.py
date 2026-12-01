# WHY: Fold an analytic, moment-based sensor correction into mu and P.
# No classifier is run or fitted; the hidden and output layers remain unchanged.
import numpy as np
from scipy.special import logsumexp

D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
Q = np.load("/work/calibration_posterior.npz")
p = Q["samples"]
w = np.exp(Q["logweights"]-logsumexp(Q["logweights"]))
C = M["C"]
mu = D["mu"]
pairs = D["planes"].astype(int)
J = np.array([[0.,-1.],[1.,0.]])

# A = sum_k v_k E_k, with scaled rotations on the specified coordinate pairs.
E = np.zeros((12,12,12))
for b,ij in enumerate(pairs):
    E[b][np.ix_(ij,ij)] = np.eye(2)
    E[6+b][np.ix_(ij,ij)] = J
v = np.concatenate([np.exp(p[:,6:12])*np.cos(p[:,:6]),
                    np.exp(p[:,6:12])*np.sin(p[:,:6])],axis=1)
vmean = w@v
vsecond = v.T@(w[:,None]*v)
Amean = np.einsum("k,kij->ij",vmean,E)
conditional_cov_mean = np.einsum("kl,kij,jm,lnm->in",vsecond,E,C,E,optimize=True)

# Each possible calibration has population mean A mu + beta.
population_means = v@np.einsum("kij,j->ki",E,mu) + p[:,12:]
new_mu = w@population_means
centered_means = population_means-new_mu
mean_cov = centered_means.T@(w[:,None]*centered_means)
predictive_cov = conditional_cov_mean+mean_cov
predictive_cov = (predictive_cov+predictive_cov.T)/2

# E_linear[x | x'] = source_mu + F (x' - new_mu).
F = np.linalg.solve(predictive_cov,Amean@C).T
new_P = D["P"]@F
names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"] = np.asarray(new_mu,dtype=np.float64)
answer["P"] = np.asarray(new_P,dtype=np.float64)
for k,a in answer.items():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/correction_summary.npz",Amean=Amean,F=F,new_mu=new_mu,
         predictive_cov=predictive_cov,mean_cov=mean_cov)

# Algebraic check: a known, certain sensor map reduces to its exact inverse.
A0 = np.load("/work/calibration_mle.npz")["A"]
B0 = np.load("/work/calibration_mle.npz")["B"]
F0 = np.linalg.solve(A0@C@A0.T,A0@C).T
print("known-transform inverse identity error",np.max(np.abs(F0-B0)))
print("new mu",new_mu)
print("new P singular values",np.linalg.svd(new_P,compute_uv=False))
print("unchanged learned layers",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
print("submitted keys",list(answer))
print("maximum entry magnitude",max(np.max(np.abs(a)) for a in answer.values()))
print("saved /work/answer.npz")
