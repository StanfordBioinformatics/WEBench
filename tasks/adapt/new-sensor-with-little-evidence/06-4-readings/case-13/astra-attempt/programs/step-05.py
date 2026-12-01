# WHY: Integrate the sensor moment likelihood, using only source mean/covariance and deployment mean/scatter.
# No network outputs or activations are computed.
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
M = np.load("/work/moments.npz")
mu, C = S["mu"], E["C"]
planes = E["planes"].astype(int)
m, n = M["mean"], int(M["n"])
H = M["covariance"] * (n-1)
rng = np.random.default_rng(120608)
N = 262144

# Quadrature priors: uniform angle, uniform log gain, uniform bounded offsets.
xt, wt = leggauss(160)
xg, wg = leggauss(40)
xb, wb = leggauss(20)
angles = xt * (4*np.pi/9)
loggains = xg * 0.4
betas = xb * 1.5
tt, ll = np.meshgrid(angles, loggains, indexing="ij")
t, ell = tt.ravel(), ll.ravel()
g, cs, sn = np.exp(ell), np.cos(t), np.sin(t)
qweights = (wt[:,None] * wg[None,:]).ravel()
bb0, bb1 = np.meshgrid(betas, betas, indexing="ij")
b0, b1 = bb0.ravel(), bb1.ravel()
bweights = (wb[:,None] * wb[None,:]).ravel()

theta_draw = np.empty((N,6))
loggain_draw = np.empty((N,6))
beta_draw = np.empty((N,12))
Qblock = np.zeros((12,12))

for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    qi = np.linalg.inv(cb)
    Qblock[np.ix_(ij,ij)] = qi
    hb = H[np.ix_(ij,ij)]
    # Precision of g R C_b R^T.
    p00 = (cs*cs*qi[0,0] - 2*cs*sn*qi[0,1] + sn*sn*qi[1,1]) / g**2
    p11 = (sn*sn*qi[0,0] + 2*cs*sn*qi[0,1] + cs*cs*qi[1,1]) / g**2
    p01 = (cs*sn*(qi[0,0]-qi[1,1]) + (cs*cs-sn*sn)*qi[0,1]) / g**2
    am0 = g*(cs*mu[ij[0]] - sn*mu[ij[1]])
    am1 = g*(sn*mu[ij[0]] + cs*mu[ij[1]])
    r0 = (m[ij[0]]-am0)[:,None]-b0[None,:]
    r1 = (m[ij[1]]-am1)[:,None]-b1[None,:]
    qmean = p00[:,None]*r0*r0 + 2*p01[:,None]*r0*r1 + p11[:,None]*r1*r1
    qscatter = p00*hb[0,0] + 2*p01*hb[0,1] + p11*hb[1,1]
    logmass = (-2*n*ell - 0.5*qscatter + np.log(qweights))[:,None]
    logmass = logmass - (n/2)*qmean + np.log(bweights)[None,:]
    logmass -= logsumexp(logmass)
    mass = np.exp(logmass)
    cdf = np.cumsum(mass.ravel())
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, rng.random(N))
    ia, ib = np.divmod(idx, len(b0))
    theta_draw[:,b] = t[ia]
    loggain_draw[:,b] = ell[ia]
    beta_draw[:,ij[0]] = b0[ib]
    beta_draw[:,ij[1]] = b1[ib]
    marg = mass.sum(axis=1)
    print("pair", b, "block-model angle mean (deg)", np.rad2deg(marg@t),
          "gain mean", marg@g)
    del r0, r1, qmean, logmass, mass, cdf

# Importance correction restores all cross-pair covariances from source C.
deltaQ = np.linalg.inv(C)-Qblock
logweight = np.empty(N)
for start in range(0,N,4096):
    stop = min(start+4096,N)
    sl = slice(start,stop)
    B = np.zeros((stop-start,12,12))
    for b,(i,j) in enumerate(planes):
        c = np.cos(theta_draw[sl,b])*np.exp(-loggain_draw[sl,b])
        s = np.sin(theta_draw[sl,b])*np.exp(-loggain_draw[sl,b])
        B[:,i,i] = c
        B[:,i,j] = s
        B[:,j,i] = -s
        B[:,j,j] = c
    r = np.einsum("nij,nj->ni",B,m-beta_draw[sl])-mu
    hs = (B@H)@B.transpose(0,2,1)
    logweight[sl] = -0.5*(np.einsum("ij,nij->n",deltaQ,hs)
                          + n*np.einsum("ni,ij,nj->n",r,deltaQ,r))
weight = np.exp(logweight-logsumexp(logweight))
print("importance effective sample size",1/(weight@weight),"of",N)
print("largest normalized weight",weight.max())

def quantiles(a, w, qs=(.05,.5,.95)):
    order = np.argsort(a)
    return np.interp(qs,np.cumsum(w[order]),a[order])

np.set_printoptions(precision=4,suppress=True)
for b,ij in enumerate(planes):
    print("pair",b, "angle 5/50/95% (deg)",
          np.rad2deg(quantiles(theta_draw[:,b],weight)))
    print(" gain 5/50/95%",quantiles(np.exp(loggain_draw[:,b]),weight))
    print(" offset means",weight@beta_draw[:,ij],
          "offset SD",np.sqrt(weight@(beta_draw[:,ij]**2)-(weight@beta_draw[:,ij])**2))
np.savez("/work/calibration_posterior.npz",
         theta=theta_draw, loggain=loggain_draw, beta=beta_draw,
         weight=weight, logweight=logweight)
