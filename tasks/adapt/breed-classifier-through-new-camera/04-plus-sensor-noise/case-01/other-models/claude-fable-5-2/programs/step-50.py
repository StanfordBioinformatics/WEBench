# WHY: build a candidate whose AC linearisation of the inverse gamma is weighted, per unit, by signal energy (prop. to brightness^2) plus sensor-noise energy (prop. to noise variance), using each unit's analytic noise share (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
s = open('/work/camlib3.py').read()
if 'def linearize_sn' not in s:
    add = r'''

def linearize_sn(Mo, De, nu, cond=True, nt=121, nh=41, power=2.0, own=True):
    """statistical linearisation with per-unit weights (1-nu_k)*m^power/E[m^power] + nu_k*sigma_v^2/E[sigma_v^2] (signal + sensor-noise energy)."""
    K = De['K']; Rpp, Rpv, Rvv = Mo['Rpp'], Mo['Rpv'], Mo['Rvv']
    muz = De['muz']; sdz = np.sqrt(De['varz']); mvr = np.repeat(Mo['mv'], 15)
    cz = K @ Rpv
    if own:
        Kt = De['Kt']; cz = Kt @ Rvv; sdz = np.sqrt(var_(Kt, Rvv)); muz = De['muz'] - De['theta']
    sv2 = np.diag(Rvv)
    t = np.linspace(-6, 6, nt); wt = np.exp(-0.5*t*t); wt /= wt.sum()
    e, we = np.polynomial.hermite_e.hermegauss(nh); we = we/we.sum()
    lo = np.repeat(-2*L.G*ROWS, 15); hi = -lo; gam = np.repeat(L.GAM, 15); grc = np.repeat(L.G*ROWS, 15)
    alpha = np.zeros((32, 45)); beta = np.zeros((32, 45))
    for k in range(32):
        z = muz[k] + sdz[k]*t
        w1 = wt*((z > 0.0) if cond else 1.0)
        cm = mvr[None, :] + np.outer(t, cz[k]/sdz[k])
        cs = np.sqrt(np.maximum(sv2 - (cz[k]/sdz[k])**2, 1e-12))
        v = cm[:, :, None] + cs[None, :, None]*e[None, None, :]
        v = np.clip(v, lo[None, :, None], hi[None, :, None])
        y = 2.0*(1.0 + v/2.0)**gam[None, :, None] - 2.0
        mlev = np.clip(0.5 + 0.25*v/grc[None, :, None], 0.02, 1.0)**power
        sig2 = L.NZ[0]**2 + L.NZ[1]**2*np.clip(0.5 + 0.25*v, 0.0, 1.0)
        W0 = w1[:, None, None]*we[None, None, :]; W0 = W0/W0.sum((0, 2), keepdims=True)
        wgt = (1.0-nu[k])*mlev/(W0*mlev).sum((0, 2), keepdims=True) + nu[k]*sig2/(W0*sig2).sum((0, 2), keepdims=True)
        Wq = W0*wgt; Wq = Wq/Wq.sum((0, 2), keepdims=True)
        Ey = (Wq*y).sum((0, 2)); Ev = (Wq*v).sum((0, 2))
        cyy = (Wq*(y-Ey[None, :, None])**2).sum((0, 2)); cvy = (Wq*(y-Ey[None, :, None])*(v-Ev[None, :, None])).sum((0, 2))
        alpha[k] = cvy/cyy; beta[k] = Ev - alpha[k]*Ey
    return alpha, beta
'''
    open('/work/camlib3.py', 'w').write(s + add)
import importlib, camlib as L, camlib3 as L3
importlib.reload(L3)
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Mf['Rpp'])
KtA = np.load('/work/Kt_A.npy')
Kdc = np.repeat(KtA.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = KtA - Kdc
S = L3.var_(Kac, Mf['Rvs']); N = L3.var_(KtA, Mf['Dn']); nu = N/(S+N)
print("noise share nu of the AC response energy per unit:", nu)
De = dict(Kt=KtA, theta=np.zeros(32), muz=muz, varz=varz, K=K)
a1, b1 = L3.linearize(Mf, De, cond=True, own=True)
a2, b2 = L3.linearize_sn(Mf, De, nu, cond=True, power=2.0, own=True)
aw, bw = L3.linearize_w(Mf, De, cond=True, power=2.0, own=True)
print("unit-mean AC alpha (G channel): cond", a1.reshape(32, 3, 15).mean(2)[:, 1], "\n   sn  ", a2.reshape(32, 3, 15).mean(2)[:, 1], "\n   weber", aw.reshape(32, 3, 15).mean(2)[:, 1])
Kp, bp = L3.assemble2(Mf, De, a1, b1, a2, b2)
L.save_candidate('/work/f_A_sn.npz', Kp, bp)
Kpw, bpw = L3.assemble2(Mf, De, a1, b1, aw, bw)
print("check weber reproduction: max |Kp diff| vs saved", np.abs(Kpw.reshape(32, 3, 3, 5) - np.load('/work/f_A_weber.npz')['conv1_w']).max())
print("bias sn:", bp, "\nbias weber:", bpw)
