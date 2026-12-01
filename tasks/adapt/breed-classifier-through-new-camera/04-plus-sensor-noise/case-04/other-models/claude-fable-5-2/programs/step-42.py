# WHY: Build a more robust variant of the analytic second-layer correction: do not rely on modelled cross-unit correlations of activation fluctuations (diagonal within-node covariance, safety factor 2), optionally restricted to units whose activation variance is mostly colour-driven. Prints model-predicted trade-offs. Weights + camera + prior only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior(); cand = np.load('/work/cand2_vm.npz')
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
M = camlib.cond_colour_model2(W, prior, cand['conv1_w'], cand['conv1_b'], scales=scales)
wts, eta, chi = M['wts'], M['eta'], M['chi']
# between-colour means: average over the texture scale within each colour node (5 scales per node, consecutive)
nsc = len(scales); wn = wts.reshape(-1,nsc); pn = wn.sum(1)
eta_c = (wn[:,:,None]*eta.reshape(-1,nsc,32)).sum(1)/pn[:,None]; chi_c = (wn[:,:,None]*chi.reshape(-1,nsc,32)).sum(1)/pn[:,None]
eb = wts@eta; cb = wts@chi
Cee_full = (wts[:,None]*(eta-eb)).T@(eta-eb)
Wc = np.einsum('n,nij->ij', wts, M['covh'])
Ch = Cee_full + Wc
between_col = (pn[:,None]*(eta_c-eb)**2).sum(0)
dcfrac = between_col/np.diag(Ch)
print("colour-driven fraction of each new unit's activation variance:\n", dcfrac)
delta = chi-eta; db = wts@delta
Cde = (wts[:,None]*(delta-db)).T@(eta-eb)
def evalK(K):
    after = wts@(((delta-db)-(eta-eb)@K.T)**2); added = np.einsum('oi,ij,oj->o', K, Wc, K); added_d = np.einsum('oi,i,oi->o', K, np.diag(Wc), K)
    return after.sum(), added.sum(), added_d.sum()
Kc = Cde@np.linalg.inv(Ch + 1e-4*np.trace(Ch)/32*np.eye(32))
def Kdiag(lam, sel=None):
    # regulariser: between-node covariance of eta + lam * diag(within-node variance); optional predictor subset
    idx = np.arange(32) if sel is None else np.where(sel)[0]
    Reg = Cee_full[np.ix_(idx,idx)] + lam*np.diag(np.diag(Wc)[idx])
    K = np.zeros((32,32)); K[:,idx] = Cde[:,idx]@np.linalg.inv(Reg); return K
print("systematic variance before: %.3f" % (wts@((delta-db)**2)).sum())
for nm,K in {'full-cov (cand4)': Kc, 'diag x1': Kdiag(1.0), 'diag x2': Kdiag(2.0), 'diag x4': Kdiag(4.0), 'diag x2, colour units>0.4': Kdiag(2.0, dcfrac>0.4), 'diag x2, colour units>0.6': Kdiag(2.0, dcfrac>0.6)}.items():
    a, ad, add = evalK(K)
    print("%-28s systematic after %.3f | added fluct (model cov) %.3f | added fluct (independent units) %.3f | |K| fro %.3f max %.3f" % (nm, a, ad, add, np.linalg.norm(K), np.abs(K).max()))
Kr = Kdiag(2.0)
camlib.apply_k(W, cand, Kr, db-Kr@eb, '/work/cand6_vmKr.npz')
np.savez('/work/K_robust.npz', K=Kr, const=db-Kr@eb)
print("units with colour fraction > 0.4:", np.where(dcfrac>0.4)[0], " >0.6:", np.where(dcfrac>0.6)[0])
print("saved cand6_vmKr (diag x2); const max abs %.3f" % np.abs(db-Kr@eb).max())
