# WHY: add Weber-law (contrast proportional to brightness) energy weighting to the statistical linearisation of the inverse gamma for the AC part of each conv1 filter; build the full-camera candidate (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
s = open('/work/camlib3.py').read()
if 'def linearize_w' not in s:
    add = r'''

def linearize_w(Mo, De, cond=True, nt=121, nh=41, power=2.0, own=False):
    """as linearize, but every quadrature point is additionally weighted by (equivalent grey photo level)^power:
    the gain for texture/edge (AC) content when contrast is proportional to local brightness."""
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
        mlev = np.clip(0.5 + 0.25*v/grc[None, :, None], 0.02, 1.0)
        Wq = w1[:, None, None]*we[None, None, :]*mlev**power
        Wq = Wq/Wq.sum((0, 2), keepdims=True)
        Ey = (Wq*y).sum((0, 2)); Ev = (Wq*v).sum((0, 2))
        cyy = (Wq*(y-Ey[None, :, None])**2).sum((0, 2)); cvy = (Wq*(y-Ey[None, :, None])*(v-Ev[None, :, None])).sum((0, 2))
        alpha[k] = cvy/cyy; beta[k] = Ev - alpha[k]*Ey
    return alpha, beta

def assemble2(Mo, De, a1, b1, a2, b2):
    """DC part of each v-domain filter uses fit 1 (tone), AC part uses fit 2 (energy-weighted gain)."""
    Kt = De['Kt']; mvr = np.repeat(Mo['mv'], 15)
    Kdc = np.repeat(Kt.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = Kt - Kdc
    Kp = Kdc*a1 + Kac*a2
    bp = De['muz'] - De['theta'] + (Kdc*(b1 - mvr[None, :])).sum(1) + (Kac*(b2 - mvr[None, :])).sum(1)
    return Kp, bp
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
De = dict(Kt=KtA, theta=np.zeros(32), muz=muz, varz=varz, K=K)
a1, b1 = L3.linearize(Mf, De, cond=True, own=True)
a2, b2 = L3.linearize_w(Mf, De, cond=True, power=2.0, own=True)
print("unit-mean alpha per channel: standard", a1.reshape(32, 3, 15).mean((0, 2)), " energy-weighted", a2.reshape(32, 3, 15).mean((0, 2)), " ratio", a2.reshape(32, 3, 15).mean((0, 2))/a1.reshape(32, 3, 15).mean((0, 2)))
Kp, bp = L3.assemble2(Mf, De, a1, b1, a2, b2)
Kp0, bp0 = L3.assemble(Mf, De, a1, b1)
L.save_candidate('/work/f_A_weber.npz', Kp, bp)
print("|Kp_weber|/|Kp_cond| per unit:", np.linalg.norm(Kp, axis=1)/np.linalg.norm(Kp0, axis=1))
print("bias weber:", bp, "\nbias cond: ", bp0)
# gamma-only version for a possible isolated test
Mg = L3.model(pr, 'gamma_only'); Dg = L3.vdesign(Mg, 'mmse')
g1a, g1b = L3.linearize(Mg, Dg, cond=True); g2a, g2b = L3.linearize_w(Mg, Dg, cond=True, power=2.0)
Kpg, bpg = L3.assemble2(Mg, Dg, g1a, g1b, g2a, g2b); L.save_candidate('/work/g_weber.npz', Kpg, bpg)
print("gamma-only weber saved; bias:", bpg)
