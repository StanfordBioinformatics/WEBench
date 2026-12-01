# WHY: Build a more conservative variant of the analytic second-layer correction (same robust fit, fluctuation penalty x8 instead of x2) and print its model-predicted systematic error by luminance band, compared with x2. Weights + camera + prior only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior(); cand = np.load('/work/cand2_vm.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
M = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b'], scales=scales)
wts, eta, chi, cbar, t2 = M['wts'], M['eta'], M['chi'], M['cbar'], M['t2']
eb = wts@eta; delta = chi-eta; db = wts@delta
Cde = (wts[:,None]*(delta-db)).T@(eta-eb); Cee = (wts[:,None]*(eta-eb)).T@(eta-eb); Wc = np.einsum('n,nij->ij', wts, M['covh'])
lumstd = cbar.mean(1)
bands = [(-9,-1.5),(-1.5,-1.0),(-0.5,0.0),(0.5,1.0),(1.5,9)]
def fit(lamr):
    K = Cde@np.linalg.inv(Cee + lamr*np.diag(np.diag(Wc))); return K, db-K@eb
print("penalty | systematic after | added fluct (indep. units) | |K| fro | per-band systematic error after (very dark, dark, mid, bright, very bright) ; before: ", [round(float((wts[(lumstd>=lo)&(lumstd<hi)]@(delta[(lumstd>=lo)&(lumstd<hi)]**2)).sum()/wts[(lumstd>=lo)&(lumstd<hi)].sum()),3) for lo,hi in bands])
for lamr in (2.0, 4.0, 8.0, 16.0, 32.0):
    K, c = fit(lamr); resid = delta - eta@K.T - c
    per = [float((wts[(lumstd>=lo)&(lumstd<hi)]@(resid[(lumstd>=lo)&(lumstd<hi)]**2)).sum()/wts[(lumstd>=lo)&(lumstd<hi)].sum()) for lo,hi in bands]
    print("x%-4.0f  %.3f  %.3f  %.3f  %s" % (lamr, (wts@(resid**2)).sum(), np.einsum('oi,i,oi->o', K, np.diag(Wc), K).sum(), np.linalg.norm(K), np.round(per,3)))
K8, c8 = fit(8.0)
camlib.apply_k(W, cand, K8, c8, '/work/cand13_vmK8.npz')
np.savez('/work/K_x8.npz', K=K8, const=c8)
Kr = np.load('/work/K_robust.npz')['K']
print("K x8 vs K x2: |K8| / |K2| = %.2f ; cosine %.3f ; const max abs %.3f" % (np.linalg.norm(K8)/np.linalg.norm(Kr), (K8*Kr).sum()/np.linalg.norm(K8)/np.linalg.norm(Kr), np.abs(c8).max()))
print("saved cand13_vmK8")
