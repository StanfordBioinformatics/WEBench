# WHY: Model-only diagnostic of the second-layer correction: predicted systematic activation error before and after the robust K as a function of the local luminance (first principal colour coordinate of the node) and texture scale, to check whether the correction leaves or creates a coherent residual at mid-tones. Weights + camera + prior only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior(); cand = np.load('/work/cand2_vm.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
M = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b'], scales=scales)
wts, eta, chi, cbar, t2 = M['wts'], M['eta'], M['chi'], M['cbar'], M['t2']
Kd = np.load('/work/K_robust.npz'); Kr, const = Kd['K'], Kd['const']
delta = chi-eta
resid = delta - eta@Kr.T - const                      # remaining conditional-mean error after correction
lam, U = np.linalg.eigh(prior['Sig_z']); order = np.argsort(lam)[::-1]; U = U[:,order]; lam = lam[order]
x1 = (cbar-prior['mu_z'])@U[:,0]/np.sqrt(lam[0]*0.86)   # approx standardised luminance coordinate of the node
lumstd = cbar.mean(1)                                    # mean colour (std units) ~ luminance
edges = [-9,-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,9]
print("luminance band (mean std-unit value of patch colour) | weight | systematic error energy before | after | mean signed residual on units [2,7,16,19,23,29,31] after")
for lo,hi in zip(edges[:-1], edges[1:]):
    sel = (lumstd>=lo)&(lumstd<hi); w = wts[sel]
    if w.sum() < 1e-6: continue
    b = (w@(delta[sel]**2)).sum()/w.sum(); a = (w@(resid[sel]**2)).sum()/w.sum()
    print("[%5.1f,%5.1f) w=%.3f  before %.3f  after %.3f | before %s | after %s" % (lo, hi, w.sum(), b, a, (w@delta[sel]/w.sum())[[2,7,16,19,23,29,31]], (w@resid[sel]/w.sum())[[2,7,16,19,23,29,31]]))
print("by texture scale t2: ", end="")
for t in np.unique(t2):
    sel = t2==t; w = wts[sel]; print("t2=%.2f: before %.3f after %.3f ; " % (t, (w@(delta[sel]**2)).sum()/w.sum(), (w@(resid[sel]**2)).sum()/w.sum()), end="")
print()
# restricted to near-neutral nodes (small chroma coordinates)
x2 = (cbar-prior['mu_z'])@U[:,1]/np.sqrt(lam[1]); x3 = (cbar-prior['mu_z'])@U[:,2]/np.sqrt(lam[2])
neu = (np.abs(x2)<1.2)&(np.abs(x3)<1.2)
for lo,hi in zip(edges[:-1], edges[1:]):
    sel = (lumstd>=lo)&(lumstd<hi)&neu&(t2<1.0); w = wts[sel]
    if w.sum() < 1e-6: continue
    print("near-neutral, low texture [%5.1f,%5.1f): before %.3f after %.3f" % (lo, hi, (w@(delta[sel]**2)).sum()/w.sum(), (w@(resid[sel]**2)).sum()/w.sum()))
