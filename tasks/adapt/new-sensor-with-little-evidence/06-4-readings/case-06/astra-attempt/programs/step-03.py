# WHY: Infer physical sensor parameters from mean/covariance summaries only.
# No network outputs or activations are computed or used.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C = np.load("/work/source_cov.npy")
mu = D["mu"]
planes = D["planes"].astype(int)
m, S, n = M["m"], M["S"], float(M["n"])
rng = np.random.default_rng(583921)
N = 240000

def quadrature(k, lo, hi):
    q, w = leggauss(k)
    return (lo+hi)/2 + (hi-lo)*q/2, w*(hi-lo)/2

ts, tw = quadrature(161, -4*np.pi/9, 4*np.pi/9)
ls, lw = quadrature(61, -.4, .4)
bs, bw = quadrature(24, -1.5, 1.5)
T, L = np.meshgrid(ts, ls, indexing="ij")
T, L = T.ravel(), L.ravel()
grid_logw = np.log((tw[:,None]*lw[None,:]).ravel())
b0,b1=np.meshgrid(bs,bs,indexing="ij")
betagrid=np.stack([b0.ravel(),b1.ravel()],axis=1)
beta_logw=np.log((bw[:,None]*bw[None,:]).ravel())
ct, st, g = np.cos(T), np.sin(T), np.exp(L)
R = np.stack([ct,-st,st,ct],axis=1).reshape(-1,2,2)
A = g[:,None,None]*R
B = R.transpose(0,2,1)/g[:,None,None]
theta_samples=np.empty((N,6))
logg_samples=np.empty((N,6))
beta_samples=np.empty((N,12))
K0 = np.zeros((12,12))

for b, ix in enumerate(planes):
    cb = C[np.ix_(ix,ix)]
    sb = S[np.ix_(ix,ix)]
    kb = np.linalg.inv(cb)
    K0[np.ix_(ix,ix)] = kb
    precision = B.transpose(0,2,1) @ kb @ B
    centered_trace = np.einsum("nij,ij->n", precision, sb)
    sensor_source_mean = np.einsum("nij,j->ni", A, mu[ix])
    log_beta = np.empty((len(T),len(betagrid)))
    for start in range(0,len(T),256):
        stop=min(start+256,len(T))
        delta=m[ix][None,None,:]-sensor_source_mean[start:stop,None,:]-betagrid[None,:,:]
        q=np.einsum("nbi,nij,nbj->nb",delta,precision[start:stop],delta,optimize=True)
        log_beta[start:stop]=-.5*n*q+beta_logw
    beta_norm=logsumexp(log_beta,axis=1)
    marginal_logp=-2*n*L-.5*n*centered_trace+beta_norm+grid_logw
    marginal_p=np.exp(marginal_logp-logsumexp(marginal_logp))
    cond_beta=np.exp(log_beta-beta_norm[:,None])
    beta_cdf=np.cumsum(cond_beta,axis=1)
    beta_cdf[:,-1]=1.
    chosen=rng.choice(len(T),size=N,p=marginal_p)
    theta_samples[:,b]=T[chosen]
    logg_samples[:,b]=L[chosen]
    beta_chosen=np.empty(N,dtype=int)
    order=np.argsort(chosen)
    sorted_grid=chosen[order]
    ends=np.r_[0,np.flatnonzero(np.diff(sorted_grid))+1,N]
    u=rng.random(N)
    for start,stop in zip(ends[:-1],ends[1:]):
        inds=order[start:stop]
        beta_chosen[inds]=np.searchsorted(beta_cdf[sorted_grid[start]],u[inds])
    beta_samples[:,ix]=betagrid[beta_chosen]
    angle_p=marginal_p.reshape(len(ts),len(ls)).sum(axis=1)
    print("plane",b,
          "theta mean/sd deg", np.mean(theta_samples[:,b])*180/np.pi,
          np.std(theta_samples[:,b])*180/np.pi,
          "P(theta>0)",np.mean(theta_samples[:,b]>0),
          "gain mean",np.exp(logg_samples[:,b]).mean(),
          "beta mean",beta_samples[:,ix].mean(0))
    np.savez_compressed(f"/work/plane_posterior_{b}.npz",
                        T=T,L=L,p=marginal_p,beta_cdf=beta_cdf.astype(np.float32),
                        betagrid=betagrid,angle_grid=ts,angle_p=angle_p)
    del log_beta, cond_beta, beta_cdf

# Correct the independent-plane proposal using all source cross-plane covariances.
deltaK=np.linalg.inv(C)-K0
logweight=np.empty(N)
for start in range(0,N,4000):
    stop=min(start+4000,N)
    sz=stop-start
    BB=np.zeros((sz,12,12))
    for b,ix in enumerate(planes):
        t=theta_samples[start:stop,b]
        invg=np.exp(-logg_samples[start:stop,b])
        c,s=np.cos(t)*invg,np.sin(t)*invg
        BB[:,ix[0],ix[0]]=c
        BB[:,ix[0],ix[1]]=s
        BB[:,ix[1],ix[0]]=-s
        BB[:,ix[1],ix[1]]=c
    transformed_cov=BB@S@BB.transpose(0,2,1)
    transformed_mean=np.einsum("nij,nj->ni",BB,m-beta_samples[start:stop])-mu
    q=np.einsum("nij,ij->n",transformed_cov,deltaK)
    q+=np.einsum("ni,ij,nj->n",transformed_mean,deltaK,transformed_mean,optimize=True)
    logweight[start:stop]=-.5*n*q
weights=np.exp(logweight-logsumexp(logweight))
print("importance ESS",1/(weights@weights),"of",N,"max weight",weights.max())
for b,ix in enumerate(planes):
    t=theta_samples[:,b]*180/np.pi
    tm=weights@t
    gm=weights@np.exp(logg_samples[:,b])
    bm=weights@beta_samples[:,ix]
    print("FULL plane",b,"theta mean/sd",tm,np.sqrt(weights@((t-tm)**2)),
          "P(theta>0)",weights@(t>0),"gain mean",gm,"beta mean",bm)
np.savez_compressed("/work/calibration_posterior.npz",
    theta=theta_samples,logg=logg_samples,beta=beta_samples,weights=weights,
    logweight=logweight,K0=K0)
