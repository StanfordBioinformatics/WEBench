# WHY: Build further pre-planned candidates from weights + prior/camera statistics only: per-unit variance matching (undo LMMSE shrinkage so each conv1 unit's pre-activation variance under the prior equals the source's), coring (threshold lowered by 0.75 analytic noise std), both, and an LMMSE variant with assumed noise std x1.5. Prints per-unit analytic statistics. No network is run on any input.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
from numpy.polynomial.hermite_e import hermegauss
np.set_printoptions(precision=3, suppress=True, linewidth=190)
prior = camlib.default_prior()
R = camlib.lmmse_inverse(W, prior)
A, Cpp, Cpy, Cyy = R['A'], R['Cpp'], R['Cpy'], R['Cyy']
Ep_vec = np.repeat(R['Ep'],15); Ey_vec = np.repeat(R['Ey'],15)
zn, zw = hermegauss(96); zw = zw/zw.sum()
Vsig = np.zeros(3)
for k in range(3):
    f = np.interp(R['m_u'][k]+R['s_u'][k]*zn, R['xg'], R['g1'][k]); Vsig[k] = (zw*f*f).sum()-(zw*f).sum()**2
Nk = R['Vy']-Vsig
print("camera-space variance per channel: total", R['Vy'], "signal", Vsig, "noise", Nk, "noise std", np.sqrt(Nk))
w1 = np.asarray(W['conv1_w'], dtype=np.float64); b1 = np.asarray(W['conv1_b'], dtype=np.float64)
wf = w1.reshape(32,-1); wp = wf@A
sig_s = np.sqrt(np.einsum('oi,ij,oj->o', wf, Cpp, wf))
sig_h = np.sqrt(np.einsum('oi,ij,oj->o', wp, Cyy, wp))
rho = sig_h/sig_s
tau = np.sqrt((wp**2)@np.repeat(Nk,15))
m_o = wf@Ep_vec + b1
print("unit: prior mean pre-act m | prior std sigma_s | rho=std(est)/std(true) | noise std tau | tau/sigma_s | residual std sqrt(1-rho^2)*sigma_s")
for o in range(32):
    print("%2d  m %6.3f  sig %5.3f  rho %.3f  tau %.3f  tau/sig %.3f  resid %.3f" % (o, m_o[o], sig_s[o], rho[o], tau[o], tau[o]/sig_s[o], np.sqrt(max(1-rho[o]**2,0))*sig_s[o]))
lam = 0.75
# LMMSE (reference): W'=wp, b'= m_o - wp@Ey
b_l = m_o - wp@Ey_vec
a = 1/rho
camlib.save_candidate(W, (a[:,None]*wp).reshape(w1.shape), m_o - a*(wp@Ey_vec), '/work/cand_vm.npz')
camlib.save_candidate(W, wp.reshape(w1.shape), b_l - lam*tau, '/work/cand_core.npz')
camlib.save_candidate(W, (a[:,None]*wp).reshape(w1.shape), m_o - a*(wp@Ey_vec) - lam*a*tau, '/work/cand_vm_core.npz')
R15 = camlib.lmmse_inverse(W, prior, noise_scale=1.5)
w15, b15 = camlib.compose_conv1(W, R15['A'], np.repeat(R15['Ep'],15), np.repeat(R15['Ey'],15))
camlib.save_candidate(W, w15, b15, '/work/cand_ns15.npz')
ref = np.load('/work/cand_lmmse.npz')
print("check lmmse reproduction: max |w diff| %.2e, max |b diff| %.2e" % (np.abs(ref['conv1_w']-wp.reshape(w1.shape)).max(), np.abs(ref['conv1_b']-b_l).max()))
print("vm gains a: min %.3f median %.3f max %.3f" % (a.min(), np.median(a), a.max()))
print("ns15: conv1_w rms %.3f (lmmse %.3f); DC colour gain:\n" % (np.sqrt((w15**2).mean()), np.sqrt((wp**2).mean())), R15['A'].reshape(3,3,5,3,15)[:,1,2].sum(-1))
