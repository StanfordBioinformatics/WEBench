# WHY: Integrate uncertainty in sensor parameters using only mean/covariance
# statistics. The result is the posterior mean inverse affine map, not a fit to
# any network outputs, labels, or activations.
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.stats import qmc, norm, chi2
import sensor_model as M
Q = np.load("/work/posterior_proposal.npz")
mode,V,H,fmode = Q["mode"],Q["V"],Q["H"],float(Q["fmode"])
chol = np.linalg.cholesky(V)
df = 12
d = 12

def integrate(seed, power=20):
    sampler = qmc.Sobol(25,scramble=True,seed=seed)
    totals = {}
    sw = sw2 = 0.
    count = 0
    batchpow = 15
    for _ in range(2**(power-batchpow)):
        q = sampler.random(2**batchpow)
        z = norm.ppf(q[:,:12])
        scale = np.sqrt(df/chi2.ppf(q[:,12],df))
        t = mode + (z@chol.T)*scale[:,None]
        u = norm.ppf(q[:,13:])
        valid = (np.all(np.abs(t[:,:6])<=M.lim,axis=1)
                 & np.all(np.abs(t[:,6:])<=.4,axis=1))
        v = M.coeff(t)
        mahal = np.sum(z*z,axis=1)*scale**2
        logw = -(M.value(t)-fmode)+(df+d)/2*np.log1p(mahal/df)
        # u parametrizes uncertainty in the population mean:
        # beta = m - A mu + A P^{-1} u / sqrt(n).
        shift = u@M.L.T/np.sqrt(M.n)
        centered = shift-M.mu
        beta = np.broadcast_to(M.m,t.shape).copy()
        mean_new = np.broadcast_to(M.m,t.shape).copy()
        for b,(i,j) in enumerate(M.pairs):
            c,s = np.cos(t[:,b]),np.sin(t[:,b])
            g = np.exp(t[:,6+b])
            beta[:,i] += g*(c*centered[:,i]-s*centered[:,j])
            beta[:,j] += g*(s*centered[:,i]+c*centered[:,j])
            mean_new[:,i] += g*(c*shift[:,i]-s*shift[:,j])
            mean_new[:,j] += g*(s*shift[:,i]+c*shift[:,j])
        valid &= np.all(np.abs(beta)<=1.5,axis=1)
        w = np.exp(np.minimum(logw,700))*valid
        sw += w.sum()
        sw2 += w@w
        count += valid.sum()
        for key,a in {"t":t,"t2":t*t,"u":u,"u2":u*u,
                      "v":v,"v2":v*v,"beta":beta,
                      "gain":np.exp(t[:,6:]),"mean_new":mean_new}.items():
            val = w@a
            totals[key] = totals.get(key,0.)+val
    out = {key:val/sw for key,val in totals.items()}
    out.update(ess=sw*sw/sw2, acceptance=count/(2**power), sw=sw)
    return out

runs = [integrate(1841),integrate(5923)]
for k,r in enumerate(runs):
    print("Integration",k,"ESS",r["ess"],"valid fraction",r["acceptance"])
    print("  angles:",r["t"][:6])
    print("  gains:",r["gain"])
    print("  standardized mean displacement:",r["u"]/np.sqrt(M.n))
print("Between-run differences:")
print("  max inverse-map coefficient:",np.max(np.abs(runs[0]["v"]-runs[1]["v"])))
print("  max standardized mean displacement:",
      np.max(np.abs(runs[0]["u"]-runs[1]["u"]))/np.sqrt(M.n))
sw = sum(r["sw"] for r in runs)
r = {k:sum(x["sw"]*x[k] for x in runs)/sw
     for k in runs[0] if k not in ("ess","acceptance","sw")}
Bbar = np.einsum("a,aij->ij",r["v"],M.E)
Pnew = M.P@Bbar
munew = M.m+np.linalg.solve(Pnew,r["u"]/np.sqrt(M.n))
print("Posterior angular standard deviations:",
      np.sqrt(r["t2"][:6]-r["t"][:6]**2))
print("Posterior log-gain standard deviations:",
      np.sqrt(r["t2"][6:]-r["t"][6:]**2))
print("Effective new mean:",munew)
print("Change from deployment sample mean:",munew-M.m)
print("Effective inverse-map pair gains:",
      np.linalg.norm(r["v"].reshape(6,2),axis=1))
names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k:np.array(M.D[k],dtype=np.float64) for k in names}
answer["mu"] = np.asarray(munew,dtype=np.float64)
answer["P"] = np.asarray(Pnew,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/posterior_summary.npz",**r,Bbar=Bbar,mu=munew,P=Pnew)
np.savez("/work/integration_0.npz",**runs[0])
np.savez("/work/integration_1.npz",**runs[1])
print("Wrote /work/answer.npz")
