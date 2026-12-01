# WHY: Numerically integrate a bounded sensor-parameter model using only source/deployment moments, not network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

S = np.load("/work/source.npz")
C = np.load("/work/source_cov.npy")
pairs = S["planes"].astype(int)
mu = S["mu"]
D = S["deploy_x"]
n = len(D)
m = D.mean(0)
scatter = (D-m).T @ (D-m)
bound = 4*np.pi/9
joint_size = 2**19
selectors = qmc.Sobol(6, scramble=True, seed=83219).random_base2(19)
params = np.empty((joint_size, 6, 4))
Qblock = np.zeros((12,12))

for b, ids in enumerate(pairs):
    c = C[np.ix_(ids,ids)]
    Q = np.linalg.inv(c)
    Qblock[np.ix_(ids,ids)] = Q
    H = scatter[np.ix_(ids,ids)]
    p = qmc.Sobol(4, scramble=True, seed=9271+b).random_base2(20)
    p[:,0] = (2*p[:,0]-1)*bound
    p[:,1] = (2*p[:,1]-1)*0.4
    p[:,2:] = (2*p[:,2:]-1)*1.5
    th, lg = p[:,0], p[:,1]
    u = np.exp(-lg)*np.cos(th)
    v = np.exp(-lg)*np.sin(th)
    r0 = u*(m[ids[0]]-p[:,2]) + v*(m[ids[1]]-p[:,3]) - mu[ids[0]]
    r1 = -v*(m[ids[0]]-p[:,2]) + u*(m[ids[1]]-p[:,3]) - mu[ids[1]]
    U00 = u*u*H[0,0] + 2*u*v*H[0,1] + v*v*H[1,1]
    U11 = v*v*H[0,0] - 2*u*v*H[0,1] + u*u*H[1,1]
    U01 = -u*v*H[0,0] + (u*u-v*v)*H[0,1] + u*v*H[1,1]
    logw = -2*n*lg - 0.5*(Q[0,0]*U00+2*Q[0,1]*U01+Q[1,1]*U11)
    logw -= 0.5*n*(Q[0,0]*r0*r0+2*Q[0,1]*r0*r1+Q[1,1]*r1*r1)
    w = np.exp(logw-logsumexp(logw))
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf,selectors[:,b])
    params[:,b,:] = p[idx]
    mean = w@p
    sd = np.sqrt(w@((p-mean)**2))
    print("pair",b,"quadrature ESS",1/(w@w),"posterior mean [angle, loggain, offsets]",mean,"sd",sd)

# Reweight the independent-pair integration to use the full source covariance.
Qdiff = np.linalg.inv(C)-Qblock
basis_inv = np.zeros((12,12,12))
for b,(i,j) in enumerate(pairs):
    basis_inv[2*b,i,i] = basis_inv[2*b,j,j] = 1
    basis_inv[2*b+1,i,j] = 1
    basis_inv[2*b+1,j,i] = -1
H = np.empty((12,12))
for a in range(12):
    for b in range(12):
        H[a,b] = np.trace(Qdiff @ basis_inv[a] @ scatter @ basis_inv[b].T)
H = (H+H.T)/2
invcoef = np.empty((joint_size,12))
r = np.empty((joint_size,12))
for b,(i,j) in enumerate(pairs):
    th,lg,bi,bj = params[:,b,:].T
    u = np.exp(-lg)*np.cos(th)
    v = np.exp(-lg)*np.sin(th)
    invcoef[:,2*b] = u
    invcoef[:,2*b+1] = v
    r[:,i] = u*(m[i]-bi)+v*(m[j]-bj)-mu[i]
    r[:,j] = -v*(m[i]-bi)+u*(m[j]-bj)-mu[j]
logw = -0.5*np.sum((invcoef@H)*invcoef,axis=1) - 0.5*n*np.sum((r@Qdiff)*r,axis=1)
weights = np.exp(logw-logsumexp(logw))
print("full covariance reweight ESS",1/(weights@weights),"of",joint_size)
for b in range(6):
    mean = weights@params[:,b,:]
    sd = np.sqrt(weights@((params[:,b,:]-mean)**2))
    print("full pair",b,"mean",mean,"sd",sd,"P(theta<0)",weights@(params[:,b,0]<0))
np.savez("/work/sensor_posterior.npz", params=params, weights=weights)
