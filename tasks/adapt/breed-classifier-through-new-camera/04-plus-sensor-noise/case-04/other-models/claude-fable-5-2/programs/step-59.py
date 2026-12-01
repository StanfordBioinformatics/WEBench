# WHY: Derive per-unit conv1 gain and threshold analytically by matching the first two moments (mean and energy) of each unit's rectified activation to the source's under the Gaussian-scale-mixture prior (a principled sparsity/noise compensation), then recompute the robust second-layer colour correction. Weights + camera equations + prior only; no network is run on any input.
import numpy as np, sys, time
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr
from scipy.optimize import least_squares
np.set_printoptions(precision=3, suppress=True, linewidth=200)
prior = camlib.default_prior()
R = camlib.lmmse_inverse2(W, prior)
wf = np.asarray(W['conv1_w'], dtype=np.float64).reshape(32,-1); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
wp = wf@R['A']; Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
m_o = wf@Ep_vec + b1
v = np.log(3.0); xs, ws = hermegauss(5); ws = ws/ws.sum()
scales = [(float(np.exp(-v/2+np.sqrt(v)*x)), float(w)) for x,w in zip(xs,ws)]
# mixture model for the plain LMMSE first layer (gain 1): component means/variances of source and new pre-activations
ML = camlib.cond_colour_model2(W, prior, wp.reshape(32,3,3,5), m_o - wp@Ey_vec, scales=scales)
wts = ML['wts']; ms, vs, msn, vsn = ML['ms'], ML['vs'], ML['msn'], ML['vsn']
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
def rmean(m, v_): s = np.sqrt(np.maximum(v_,1e-12)); return m*ndtr(m/s)+s*phi(m/s)
def rm2(m, v_): s = np.sqrt(np.maximum(v_,1e-12)); return (m*m+s*s)*ndtr(m/s)+m*s*phi(m/s)
Eh = wts@rmean(ms, vs); Eh2 = wts@rm2(ms, vs)
mbar_n = wts@msn                                   # mean of new pre-activation (gain 1)
a_sol = np.zeros(32); t_sol = np.zeros(32)
gv = np.load('/work/gains_c2e.npz'); avm = gv['avm']
for o in range(32):
    def res(p):
        a, t = np.exp(p[0]), p[1]
        mm = a*(msn[:,o]-mbar_n[o]) + mbar_n[o] - t; vv = a*a*vsn[:,o]
        return [(wts@rmean(mm, vv))/Eh[o]-1, (wts@rm2(mm, vv))/Eh2[o]-1]
    sol = least_squares(res, [np.log(avm[o]), 0.0], xtol=1e-12, ftol=1e-12)
    a_sol[o], t_sol[o] = np.exp(sol.x[0]), sol.x[1]
    if np.abs(sol.fun).max() > 1e-6: print("unit", o, "not matched:", sol.fun)
# analytic noise std of each unit at gain 1
Nk = R['Vy']-R['Vsig']; tau = np.sqrt((wp**2)@np.repeat(Nk,15))
print("unit | VM gain | 2-moment gain | threshold t | t/(a*tau) | source: mean act, kurtosis-like E[h^2]/E[h]^2 | new at VM: mean act")
for o in range(32):
    mm = avm[o]*(msn[:,o]-mbar_n[o]) + mbar_n[o]; vv = avm[o]**2*vsn[:,o]
    print("%2d  %.3f  %.3f  %+.3f  %+.2f | %.3f %.2f | %.3f" % (o, avm[o], a_sol[o], t_sol[o], t_sol[o]/(a_sol[o]*tau[o]), Eh[o], Eh2[o]/Eh[o]**2, wts@rmean(mm, vv)))
print("mean t/(a tau): %.2f ; mean gain ratio to VM: %.3f" % (np.mean(t_sol/(a_sol*tau)), np.mean(a_sol/avm)))
w_new = (a_sol[:,None]*wp).reshape(32,3,3,5); b_new = mbar_n - t_sol - a_sol*(wp@Ey_vec) + (m_o - mbar_n)*0
# note: mbar_n equals m_o up to quadrature (the LMMSE layer preserves the pre-activation mean); bias written from the fitted form a*(s'-mbar)+mbar-t
b_new = m_o - wp@Ey_vec + (1-a_sol)*(mbar_n - (m_o - wp@Ey_vec) - wp@Ey_vec*0) - t_sol
# explicit and unambiguous: s'' = a*(s1 - mbar_n) + mbar_n - t with s1 = wp.y + (m_o - wp.Ey)  =>  weights a*wp, bias a*(m_o - wp.Ey - mbar_n) + mbar_n - t
b_new = a_sol*(m_o - wp@Ey_vec - mbar_n) + mbar_n - t_sol
camlib.save_candidate(W, w_new, b_new, '/work/cand8_m2.npz')
M = camlib.cond_colour_model2(W, prior, w_new, b_new, scales=scales)
w8, eta, chi = M['wts'], M['eta'], M['chi']; eb = w8@eta; cb = w8@chi; delta = chi-eta; db = w8@delta
print("check: mean activation source %s\n new %s" % (cb[:8], eb[:8]))
Cde = (w8[:,None]*(delta-db)).T@(eta-eb); Cee = (w8[:,None]*(eta-eb)).T@(eta-eb); Wc = np.einsum('n,nij->ij', w8, M['covh'])
Kr = Cde@np.linalg.inv(Cee + 2.0*np.diag(np.diag(Wc))); const = db - Kr@eb
print("K for cand8: systematic before %.3f after %.3f added %.3f ; const max abs %.3f ; |K| fro %.3f" % ((w8@((delta-db)**2)).sum(), (w8@(((delta-db)-(eta-eb)@Kr.T)**2)).sum(), np.einsum('oi,ij,oj->o', Kr, Wc, Kr).sum(), np.abs(const).max(), np.linalg.norm(Kr)))
camlib.apply_k(W, np.load('/work/cand8_m2.npz'), Kr, const, '/work/cand8_m2Kr.npz')
print("saved cand8_m2 and cand8_m2Kr")
