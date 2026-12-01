# WHY: Build one pre-specified noise-compensation candidate: per-unit soft threshold at 0.5 analytic noise std (halves expected noise-only activation), gain re-solved so the unit's activation energy matches the source's under the scale-mixture prior, then the robust second-layer colour correction recomputed. Weights + camera equations + prior only; no network is run on any input.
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
wts = ML['wts']; ms, vs, msn, vsn = ML['ms'], ML['vs'], ML['msn'], ML['vsn']
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
def rmean(m, v_): s = np.sqrt(np.maximum(v_,1e-12)); return m*ndtr(m/s)+s*phi(m/s)
def rm2(m, v_): s = np.sqrt(np.maximum(v_,1e-12)); return (m*m+s*s)*ndtr(m/s)+m*s*phi(m/s)
Eh = wts@rmean(ms, vs); Eh2 = wts@rm2(ms, vs); mbar = wts@msn
Nk = R['Vy']-R['Vsig']; tau = np.sqrt((wp**2)@np.repeat(Nk,15))
lam = 0.5
a_sol = np.zeros(32); a_en0 = np.zeros(32)
for o in range(32):
    def f(a, lam_=lam):
        mm = a*(msn[:,o]-mbar[o]) + mbar[o] - lam_*a*tau[o]; return (wts@rm2(mm, a*a*vsn[:,o]))/Eh2[o]-1
    a_sol[o] = brentq(f, 0.5, 4.0); a_en0[o] = brentq(lambda a: f(a, 0.0), 0.5, 4.0)
avm = np.load('/work/gains_c2e.npz')['avm']
t_sol = lam*a_sol*tau
mean_new = np.array([wts@rmean(a_sol[o]*(msn[:,o]-mbar[o])+mbar[o]-t_sol[o], a_sol[o]**2*vsn[:,o]) for o in range(32)])
print("unit | VM gain | energy-matched gain (no threshold) | gain with threshold | threshold | mean activation: source, new")
for o in range(32): print("%2d  %.3f  %.3f  %.3f  %.3f | %.3f %.3f" % (o, avm[o], a_en0[o], a_sol[o], t_sol[o], Eh[o], mean_new[o]))
w_new = (a_sol[:,None]*wp).reshape(32,3,3,5)
b_new = a_sol*(m_o - wp@Ey_vec - mbar) + mbar - t_sol
camlib.save_candidate(W, w_new, b_new, '/work/cand9_c.npz')
M = camlib.cond_colour_model2(W, prior, w_new, b_new, scales=scales)
w9, eta, chi = M['wts'], M['eta'], M['chi']; eb = w9@eta; cb = w9@chi; delta = chi-eta; db = w9@delta
Cde = (w9[:,None]*(delta-db)).T@(eta-eb); Cee = (w9[:,None]*(eta-eb)).T@(eta-eb); Wc = np.einsum('n,nij->ij', w9, M['covh'])
Kr = Cde@np.linalg.inv(Cee + 2.0*np.diag(np.diag(Wc))); const = db - Kr@eb
print("K for cand9: systematic before %.3f after %.3f added %.3f ; mean activation deficit (source-new) mean %.3f max %.3f ; const max abs %.3f ; |K| fro %.3f" % ((w9@((delta-db)**2)).sum(), (w9@(((delta-db)-(eta-eb)@Kr.T)**2)).sum(), np.einsum('oi,ij,oj->o', Kr, Wc, Kr).sum(), db.mean(), db.max(), np.abs(const).max(), np.linalg.norm(Kr)))
camlib.apply_k(W, np.load('/work/cand9_c.npz'), Kr, const, '/work/cand9_cKr.npz')
# expected noise-only activation (flat region at the unit's mean operating point) before/after, per unit
sp_vm = avm*tau*(phi(0)); sp_new = a_sol*tau*(phi(lam) - lam*(1-ndtr(lam)))
print("expected noise-only activation: VM %s\n with threshold %s" % (sp_vm[[0,6,9,10,12,16,19,24,31]], sp_new[[0,6,9,10,12,16,19,24,31]]))
print("saved cand9_c and cand9_cKr")
