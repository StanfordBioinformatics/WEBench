# WHY: Quantify uncertainty in the moment-based sensor estimate using a bounded
# Gaussian sampling model and uniform priors on angles, log gains, and offsets.
# All likelihood calculations use only supplied means/covariances, not network behavior.
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from scipy.special import gammaln, logsumexp
from calibrate import *

pmle = np.load("/work/calibration_mle.npz")["p"]
un = minimize(objective, pmle, jac=True, method="BFGS",
              options={"gtol":1e-9,"maxiter":1000})
pcenter = un.x
H = approx_derivative(lambda p: objective(p)[1],pcenter,method="3-point")
H = (H+H.T)/2
V = np.linalg.inv(H)
L = np.linalg.cholesky(V)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
print("unconstrained estimate angles",np.rad2deg(pcenter[:6]))
print("local angle standard deviations, degrees",np.rad2deg(np.sqrt(np.diag(V)[:6])))
print("local log gain standard deviations",np.sqrt(np.diag(V)[6:12]))
print("unconstrained offsets",pcenter[12:])
print("local offset standard deviations",np.sqrt(np.diag(V)[12:]))
print("Hessian eigenvalue range",np.linalg.eigvalsh(H)[[0,-1]])

# Basis representation of the inverse sensor map, for efficient moment likelihoods.
E = np.zeros((12,12,12))
for b,ij in enumerate(pairs):
    E[b][np.ix_(ij,ij)] = np.eye(2)
    E[6+b][np.ix_(ij,ij)] = -J
K = np.einsum("ab,kbc,cd,lad->kl",Ci,E,S,E,optimize=True)
K = (K+K.T)/2
def objectives_batch(p):
    t,l,bet = p[:,:6],p[:,6:12],p[:,12:]
    v = np.concatenate([np.exp(-l)*np.cos(t),np.exp(-l)*np.sin(t)],axis=1)
    q = m[None,:]-bet
    r = np.empty_like(q)
    for b,(i,j) in enumerate(pairs):
        r[:,i] = v[:,b]*q[:,i]+v[:,6+b]*q[:,j]-mu[i]
        r[:,j] = -v[:,6+b]*q[:,i]+v[:,b]*q[:,j]-mu[j]
    return n*(2*l.sum(axis=1)+.5*(np.sum((v@K)*v,axis=1)+np.sum((r@Ci)*r,axis=1)))
print("batch objective verification",objectives_batch(pcenter[None,:])[0]-objective(pcenter,False))

# A normal / Student-t mixture proposal covers the mildly skewed posterior.
rng = np.random.default_rng(610741)
d,df = 24,10
lnorm0 = -.5*d*np.log(2*np.pi)
lt0 = gammaln((df+d)/2)-gammaln(df/2)-.5*d*np.log(df*np.pi)
lower = np.array([b[0] for b in bounds])
upper = np.array([b[1] for b in bounds])
sample_parts, weight_parts = [],[]
total = 1200000
for start in range(0,total,20000):
    nn = min(20000,total-start)
    v = rng.normal(size=(nn,d))
    heavy = rng.random(nn)<.30
    v[heavy] /= np.sqrt(rng.chisquare(df,heavy.sum())/df)[:,None]
    p = pcenter+v@L.T
    valid = np.all((p>=lower)&(p<=upper),axis=1)
    p,v = p[valid],v[valid]
    r2 = np.sum(v*v,axis=1)
    lq = np.logaddexp(np.log(.7)+lnorm0-.5*r2,
                      np.log(.3)+lt0-.5*(df+d)*np.log1p(r2/df))
    logw = -(objectives_batch(p)-un.fun)-lq+lnorm0
    sample_parts.append(p)
    weight_parts.append(logw)
ps = np.concatenate(sample_parts)
lw = np.concatenate(weight_parts)
w = np.exp(lw-logsumexp(lw))
postmean = w@ps
postsd = np.sqrt(w@((ps-postmean)**2))
ess = 1/np.sum(w*w)
np.savez("/work/calibration_posterior.npz",samples=ps,logweights=lw,
         pcenter=pcenter,V=V,postmean=postmean,postsd=postsd)
print("draws, within bounds, effective sample size",total,len(ps),ess)
print("largest normalized importance weight",w.max())
print("posterior mean angles, degrees",np.rad2deg(postmean[:6]))
print("posterior angle SD, degrees",np.rad2deg(postsd[:6]))
print("posterior mean log gains",postmean[6:12])
print("posterior log gain SD",postsd[6:12])
print("posterior mean offsets",postmean[12:])
print("posterior offset SD",postsd[12:])
for k in range(4):
    sl = slice(k*len(ps)//4,(k+1)*len(ps)//4)
    ww = w[sl]/w[sl].sum()
    print("quarter",k,"angles",np.rad2deg(ww@ps[sl,:6]),"offset6",ww@ps[sl,18])
