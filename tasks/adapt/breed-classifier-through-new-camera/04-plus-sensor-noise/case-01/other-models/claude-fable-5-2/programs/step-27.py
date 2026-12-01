# WHY: analytic (prior-model) border-error analysis of the v-domain conv1 filters under zero padding, plus band-equalised and border-aware PSE designs (weights + camera equations + prior only; no network run)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
K = L.SRC['conv1_w'].reshape(32, 45)
Rpp, Rpv, Rvv = Mf['Rpp'], Mf['Rpv'], Mf['Rvv']
pos = [(a, b) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2)]
def mask(miss_rows=(), miss_cols=()):
    m = np.array([0.0 if (a in miss_rows or b in miss_cols) else 1.0 for (a, b) in pos])
    return np.tile(m, 3)
cases = {'interior': (mask(), 930), 'top': (mask(miss_rows=(-1,)), 30), 'left': (mask(miss_cols=(-2, -1)), 31), 'right': (mask(miss_cols=(2,)), 31),
         'topleft': (mask((-1,), (-2, -1)), 1), 'topright': (mask((-1,), (2,)), 1)}
Qp = L3.pse_Q(pr, Mf, mode='pse')
def errvar(Kt, m, target_Q=None):
    """relative error variance of Kt (masked) acting on v vs the masked source filter acting on p"""
    Km = K*m; Ktm = Kt*m
    e = L3.var_(Ktm, Rvv) - 2*np.einsum('ki,ij,kj->k', Km, Rpv, Ktm) + L3.var_(Km, Rpp)
    return e/L3.var_(Km, Rpp), L3.var_(Ktm, Rvv)/L3.var_(Km, Rpp)
De_pse = L3.vdesign(Mf, 'vmac', Gm=Qp @ np.linalg.inv(Rvv)); De_mmse = L3.vdesign(Mf, 'mmse')
for nm, De in (('mmse', De_mmse), ('pse', De_pse)):
    for cn, (m, cnt) in cases.items():
        e, vr = errvar(De['Kt'], m)
        print("%-5s %-9s rel err var: mean %.3f max %.3f | response variance ratio adapted/source: mean %.3f min %.3f max %.3f" % (nm, cn, e.mean(), e.max(), vr.mean(), vr.min(), vr.max()))
# ---- border-aware design: position-averaged normal equations with zero-padding masks (weights = share of output positions, optionally boosted)
def design_avg(Q, boost=1.0):
    Anum = np.zeros((45, 45)); Aden = np.zeros((45, 45))
    tot = sum((cnt if cn == 'interior' else boost*cnt) for cn, (m, cnt) in cases.items())
    Ks = []
    for cn, (m, cnt) in cases.items():
        w = (cnt if cn == 'interior' else boost*cnt)/tot
        Pm = np.diag(m)
        Anum += w*(Pm @ Q @ Pm); Aden += w*(Pm @ Rvv @ Pm)
    return Anum, Aden
def solve_avg(Q, boost):
    # per unit: minimise sum_c w_c E|Kt P_c v - K P_c phat|^2  ->  Kt (sum_c w_c P_c Rvv P_c) = sum_c w_c (K P_c) Q P_c
    tot = sum((cnt if cn == 'interior' else boost*cnt) for cn, (m, cnt) in cases.items())
    num = np.zeros((32, 45)); den = np.zeros((45, 45))
    for cn, (m, cnt) in cases.items():
        w = (cnt if cn == 'interior' else boost*cnt)/tot
        num += w*((K*m) @ Q)*m; den += w*(Rvv*np.outer(m, m))
    return num @ np.linalg.inv(den)
for boost in (1.0, 4.0):
    Kt_b = solve_avg(Qp, boost)
    # re-apply DC/AC variance matching on the interior statistics
    Gm_eff = np.linalg.lstsq(K, Kt_b, rcond=None)[0]     # not used for design; Kt_b is used directly below
    for cn, (m, cnt) in cases.items():
        e, vr = errvar(Kt_b, m)
        print("pse border-aware boost %.0f %-9s rel err var: mean %.3f max %.3f | var ratio mean %.3f" % (boost, cn, e.mean(), e.max(), vr.mean()))
    np.save('/work/Kt_pse_border%d.npy' % int(boost), Kt_b)
