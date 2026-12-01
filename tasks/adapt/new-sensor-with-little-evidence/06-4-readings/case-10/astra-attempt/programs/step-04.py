# WHY: Numerically integrate a sensor-calibration posterior from supplied means/covariances, not network behavior.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
ms = np.load("/work/moments.npz")
C, planes, mu = e["C"], e["planes"].astype(int), s["mu"]
m, scatter = ms["mean"], ms["scatter"]
n = 4
Npow = 20
keep = 2**18
rng = np.random.default_rng(781)
saved = {}
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    u = qmc.Sobol(4, scramble=True, seed=918+b).random_base2(Npow)
    theta = (2*u[:,0]-1)*(4*np.pi/9)
    logg = (2*u[:,1]-1)*0.4
    beta = (2*u[:,2:]-1)*1.5
    g = np.exp(logg)
    cs, sn = np.cos(theta), np.sin(theta)
    A = np.empty((len(u),2,2))
    A[:,0,0] = g*cs
    A[:,0,1] = -g*sn
    A[:,1,0] = g*sn
    A[:,1,1] = g*cs
    B = np.swapaxes(A,1,2)/(g*g)[:,None,None]
    prec = np.linalg.inv(C[np.ix_(ix,ix)])
    Sb = scatter[np.ix_(ix,ix)]
    t = np.einsum("nij,nj->ni", B, m[ix]-beta)-mu[ix]
    quadmean = n*np.einsum("ni,ij,nj->n",t,prec,t)
    quadscatter = np.einsum("ij,nik,kl,njl->n",prec,B,Sb,B,optimize=True)
    lw = -2*n*logg - 0.5*(quadmean+quadscatter)
    lw -= logsumexp(lw)
    p = np.exp(lw)
    ids = np.searchsorted(np.cumsum(p), (np.arange(keep)+rng.random())/keep)
    pars = np.column_stack([theta,logg,beta])[ids]
    rng.shuffle(pars)
    saved[f"pair{b}"] = pars
    print("pair", b, "quadrature ESS", round(1/np.dot(p,p)))
    print("theta deg: mean, sd, 5/50/95%",
          np.rad2deg(np.dot(p,theta)),
          np.rad2deg(np.sqrt(np.dot(p,(theta-np.dot(p,theta))**2))),
          np.rad2deg(np.quantile(pars[:,0],[.05,.5,.95])))
    print("gain: mean, 5/50/95%", np.dot(p,g),
          np.quantile(np.exp(pars[:,1]),[.05,.5,.95]))
    print("beta mean", p@beta, "beta sd",
          np.sqrt(p@(beta*beta)-(p@beta)**2))
np.savez("/work/pair_posterior.npz", **saved)
