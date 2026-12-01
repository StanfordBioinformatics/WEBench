# WHY: Combine pairwise sensor integrals using the full source covariance, then derive an affine decoder by analytic moment propagation.
import numpy as np
from scipy.special import logsumexp
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
ms = np.load("/work/moments.npz")
ps = np.load("/work/pair_posterior.npz")
planes = e["planes"].astype(int)
order = planes.ravel()
C = e["C"][np.ix_(order,order)]
mu = s["mu"][order]
m = ms["mean"][order]
scatter = ms["scatter"][np.ix_(order,order)]
n = 4
N = 2**19
rng = np.random.default_rng(13579)
par = np.stack([ps[f"pair{b}"][rng.integers(0, len(ps[f"pair{b}"]), N)]
                for b in range(6)], axis=1)
theta, logg, beta = par[:,:,0], par[:,:,1], par[:,:,2:]
g = np.exp(logg)
A = np.empty((N,6,2,2))
A[:,:,0,0] = g*np.cos(theta)
A[:,:,0,1] = -g*np.sin(theta)
A[:,:,1,0] = g*np.sin(theta)
A[:,:,1,1] = g*np.cos(theta)
B = A.swapaxes(2,3)/(g*g)[:,:,None,None]
t = np.einsum("nbij,nbj->nbi", B, m.reshape(6,2)-beta)-mu.reshape(6,2)
prec0 = np.zeros((12,12))
for b in range(6):
    sl = slice(2*b,2*b+2)
    prec0[sl,sl] = np.linalg.inv(C[sl,sl])
delta = np.linalg.inv(C)-prec0
tf = t.reshape(N,12)
correction = n*np.einsum("ni,ij,nj->n",tf,delta,tf,optimize=True)
for b in range(6):
    for c in range(b,6):
        db = delta[2*b:2*b+2,2*c:2*c+2]
        sc = scatter[2*b:2*b+2,2*c:2*c+2]
        q = np.einsum("ij,nik,kl,njl->n",db,B[:,b],sc,B[:,c],optimize=True)
        correction += q*(1 if b==c else 2)
lw = -0.5*correction
p = np.exp(lw-logsumexp(lw))
print("Full-covariance importance ESS:", 1/np.dot(p,p))
Amean_blocks = np.einsum("n,nbij->bij",p,A)
Bmean_blocks = np.einsum("n,nbij->bij",p,B)
betamean = np.einsum("n,nbi->bi",p,beta)
source_mean_new = np.einsum("nbij,bj->nbi",A,mu.reshape(6,2))+beta
source_mean_new = source_mean_new.reshape(N,12)
newmean = p@source_mean_new
dmean = source_mean_new-newmean
newcov = np.einsum("n,ni,nj->ij",p,dmean,dmean,optimize=True)
for b in range(6):
    for c in range(6):
        cb = C[2*b:2*b+2,2*c:2*c+2]
        newcov[2*b:2*b+2,2*c:2*c+2] += np.einsum(
            "n,nik,kl,njl->ij",p,A[:,b],cb,A[:,c],optimize=True)
Amean = np.zeros((12,12))
Bmean = np.zeros((12,12))
for b in range(6):
    Amean[2*b:2*b+2,2*b:2*b+2] = Amean_blocks[b]
    Bmean[2*b:2*b+2,2*b:2*b+2] = Bmean_blocks[b]
cmean = -np.einsum("n,nbij,nbj->bi",p,B,beta).ravel()
K = np.linalg.solve(newcov, Amean@C).T
errorcov = C-K@Amean@C
errorcov = (errorcov+errorcov.T)/2
undo = np.argsort(order)
def mat_original(a):
    return a[np.ix_(undo,undo)]
calibration = dict(
    newmean=newmean[undo], newcov=mat_original(newcov),
    Amean=mat_original(Amean), Bmean=mat_original(Bmean),
    betamean=betamean.ravel()[undo], cmean=cmean[undo],
    K=mat_original(K), errorcov=mat_original(errorcov))
np.savez("/work/calibration.npz", **calibration)
np.set_printoptions(precision=5, suppress=True)
for b in range(6):
    thm = p@theta[:,b]
    thsd = np.sqrt(p@(theta[:,b]-thm)**2)
    print("pair",b, "theta mean/sd deg",np.rad2deg([thm,thsd]),
          "gain mean",p@g[:,b], "beta mean",betamean[b])
Q = s["P"]@calibration["errorcov"]@s["P"].T
print("Whitened residual covariance eigenvalues:", np.linalg.eigvalsh(Q))
print("Whitened residual trace:", np.trace(Q))
print("Estimated new population mean:", calibration["newmean"])
print("Decoder K:\n",calibration["K"])
