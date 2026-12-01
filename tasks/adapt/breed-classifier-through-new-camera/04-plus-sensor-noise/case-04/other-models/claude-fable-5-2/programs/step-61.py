# WHY: Build the cleaner variant of the pre-specified noise compensation: keep variance-matched gains as the base, apply the 0.5-noise-std soft threshold and raise each gain only by the factor that restores the unit's own activation energy lost to the threshold (computed under the scale-mixture prior); recompute the robust colour correction. Weights + camera equations + prior only; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr
from scipy.optimize import brentq
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior()
R = camlib.lmmse_inverse2(W, prior)
wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
wp = wf@R['A']; Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
m_o = wf@Ep_vec + b1
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
ML = camlib.cond_colour_model2(W, prior, wp.reshape(32,3,3,5), m_o - wp@Ey_vec, scales=scales)
wts = ML['wts']; msn, vsn = ML['msn'], ML['vsn']; mbar = wts@msn
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
def rm2(m, v_): s = np.sqrt(np.maximum(v_,1e-12)); return (m*m+s*s)*ndtr(m/s)+m*s*phi(m/s)
Nk = R['Vy']-R['Vsig']; tau = np.sqrt((wp**2)@np.repeat(Nk,15))
avm = np.load('/work/gains_c2e.npz')['avm']; lam = 0.5
a_new = np.zeros(32)
for o in range(32):
    e0 = wts@rm2(avm[o]*(msn[:,o]-mbar[o])+mbar[o], avm[o]**2*vsn[:,o])          # energy of the variance-matched unit, no threshold
    f = lambda a: (wts@rm2(a*(msn[:,o]-mbar[o])+mbar[o]-lam*a*tau[o], a*a*vsn[:,o]))/e0-1
    a_new[o] = brentq(f, 0.5, 5.0)
t_new = lam*a_new*tau
print("gain ratio to variance-matched:", a_new/avm)
print("thresholds:", t_new)
w_new = (a_new[:,None]*wp).reshape(32,3,3,5)
b_new = a_new*(m_o - wp@Ey_vec - mbar) + mbar - t_new
camlib.save_candidate(W, w_new, b_new, '/work/cand10_c.npz')
M = camlib.cond_colour_model2(W, prior, w_new, b_new, scales=scales)
w9, eta, chi = M['wts'], M['eta'], M['chi']; eb = w9@eta; cb = w9@chi; delta = chi-eta; db = w9@delta
Cde = (w9[:,None]*(delta-db)).T@(eta-eb); Cee = (w9[:,None]*(eta-eb)).T@(eta-eb); Wc = np.einsum('n,nij->ij', w9, M['covh'])
Kr = Cde@np.linalg.inv(Cee + 2.0*np.diag(np.diag(Wc))); const = db - Kr@eb
print("K for cand10: systematic before %.3f after %.3f added %.3f ; mean activation deficit mean %.3f max %.3f ; const max abs %.3f ; |K| fro %.3f" % ((w9@((delta-db)**2)).sum(), (w9@(((delta-db)-(eta-eb)@Kr.T)**2)).sum(), np.einsum('oi,ij,oj->o', Kr, Wc, Kr).sum(), db.mean(), db.max(), np.abs(const).max(), np.linalg.norm(Kr)))
camlib.apply_k(W, np.load('/work/cand10_c.npz'), Kr, const, '/work/cand10_cKr.npz')
d = np.load('/work/cand10_cKr.npz'); ref = np.load('/work/cand2_vm.npz')
print("cand10 vs cand2_vm conv1: rel diff w %.3f ; bias diff max %.3f" % (np.linalg.norm(d['conv1_w']-ref['conv1_w'])/np.linalg.norm(ref['conv1_w']), np.abs(d['conv1_b']-ref['conv1_b']).max()))
print("saved cand10_c, cand10_cKr")
