# WHY: add border-aware (position-averaged, zero-padding masks) PSE design with DC/AC variance matching and optional band-power equalisation to the library; build no-gamma diagnostic candidates (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
add = r'''

POS = [(a, b) for a in (-1, 0, 1) for b in (-2, -1, 0, 1, 2)]
def _mask(miss_rows=(), miss_cols=()):
    m = np.array([0.0 if (a in miss_rows or b in miss_cols) else 1.0 for (a, b) in POS]); return np.tile(m, 3)
CASES = {'interior': (_mask(), 930), 'top': (_mask(miss_rows=(-1,)), 30), 'left': (_mask(miss_cols=(-2, -1)), 31), 'right': (_mask(miss_cols=(2,)), 31),
         'topleft': (_mask((-1,), (-2, -1)), 1), 'topright': (_mask((-1,), (2,)), 1)}

def pse_Q2(prior, Mo, N=128, mode='pse', gains=None, centers=(0.4, 1.2, 2.0, 2.8)):
    """as pse_Q, with an optional radial gain profile (linear interpolation of gains at band centres) on the target restoration."""
    S, H, A, Sp, Qv = spectral(prior, Mo, N)
    C = Mo['C']
    if mode == 'wiener':
        T = Sp @ np.swapaxes(A, -1, -2)
    else:
        ev, evec = np.linalg.eigh(Qv)
        Qh = (evec*np.sqrt(ev)[..., None, :]) @ np.swapaxes(evec, -1, -2)
        Qmh = (evec/np.sqrt(ev)[..., None, :]) @ np.swapaxes(evec, -1, -2)
        ec, vc = np.linalg.eigh(C); Ch = (vc*np.sqrt(ec)) @ vc.T; C32 = (vc*ec**1.5) @ vc.T
        Sph = np.sqrt(S)[:, :, None, None]*Ch[None, None]; Sp32 = (S**1.5)[:, :, None, None]*C32[None, None]
        Lm, sg, Rt = np.linalg.svd(Qmh @ A @ Sp32)
        T = Sph @ (np.swapaxes(Rt, -1, -2) @ np.swapaxes(Lm, -1, -2)) @ Qh
    if gains is not None:
        w = 2*np.pi*np.fft.fftfreq(N); wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2 + wy**2)
        T = T*np.interp(rad, centers, gains)[:, :, None, None]
    Tl = np.real(np.fft.ifft2(T, axes=(0, 1)))
    Q = np.zeros((45, 45))
    for c in range(3):
        for cp in range(3):
            for i, (a, b) in enumerate(POS):
                for j, (a2, b2) in enumerate(POS):
                    Q[c*15+i, cp*15+j] = Tl[(a-a2) % N, (b-b2) % N, c, cp]
    return Q

def solve_avg(Kin, Q, Rvv, boost=4.0):
    """position-averaged normal equations over interior + zero-padded border windows (border weights boosted)."""
    tot = sum((cnt if cn == 'interior' else boost*cnt) for cn, (m, cnt) in CASES.items())
    num = np.zeros((Kin.shape[0], 45)); den = np.zeros((45, 45))
    for cn, (m, cnt) in CASES.items():
        w = (cnt if cn == 'interior' else boost*cnt)/tot
        num += w*((Kin*m) @ Q)*m; den += w*(Rvv*np.outer(m, m))
    return num @ np.linalg.inv(den)

def vdesign2(prior, Mo, mode='pse', boost=4.0, band_eq=0, damp=0.5, verbose=False):
    """border-aware windowed design (pse or wiener target) with DC/AC variance matching; optional band-power equalisation iterations."""
    K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
    Rpp, Rvv = Mo['Rpp'], Mo['Rvv']
    Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = K - Kdc
    gains = np.ones(4)
    for it in range(band_eq + 1):
        Q = pse_Q2(prior, Mo, mode=mode, gains=(None if band_eq == 0 else gains))
        Pdc = solve_avg(Kdc, Q, Rvv, boost); Pac = solve_avg(Kac, Q, Rvv, boost)
        if mode == 'pse':
            vd = var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(var_(Pdc, Rvv), 1e-12)), 1.0)
            a_ac = np.sqrt(var_(Kac, Rpp)/var_(Pac, Rvv))
        else:
            a_dc = np.ones(32); a_ac = np.ones(32)
        Kt = a_dc[:, None]*Pdc + a_ac[:, None]*Pac
        be = band_energy(prior, Mo, Kt)
        ratio = np.array([float(x[1].sum()/x[0].sum()) for x in be])
        if verbose: print("  it", it, "gains", np.round(gains, 3), "band power ratio", np.round(ratio, 3), "mean a_ac %.3f" % a_ac.mean())
        if it < band_eq: gains = gains*ratio**(-damp)
    muz = K @ np.repeat(Mo['mp'], 15) + b
    return dict(Kt=Kt, theta=np.zeros(32), muz=muz, varz=var_(K, Rpp), a_ac=a_ac, a_dc=a_dc, K=K, gains=gains, ratio=ratio)

def border_report(Mo, Kt):
    K = L.SRC['conv1_w'].reshape(32, 45); out = {}
    for cn, (m, cnt) in CASES.items():
        Km = K*m; Ktm = Kt*m
        e = var_(Ktm, Mo['Rvv']) - 2*np.einsum('ki,ij,kj->k', Km, Mo['Rpv'], Ktm) + var_(Km, Mo['Rpp'])
        out[cn] = (float((e/var_(Km, Mo['Rpp'])).mean()), float((var_(Ktm, Mo['Rvv'])/var_(Km, Mo['Rpp'])).mean()))
    return out
'''
s = open('/work/camlib3.py').read()
if 'def vdesign2' not in s:
    open('/work/camlib3.py', 'w').write(s + add)
import importlib, camlib as L, camlib3 as L3
importlib.reload(L3)
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
mv_rep = np.repeat(Mf['mv'], 15)
print("== border-aware PSE"); D2 = L3.vdesign2(pr, Mf, 'pse', boost=4.0, band_eq=0, verbose=True)
print("   border report (rel err var, var ratio):", {k: (round(v[0], 3), round(v[1], 3)) for k, v in L3.border_report(Mf, D2['Kt']).items()})
print("== border-aware PSE + band equalisation"); D3 = L3.vdesign2(pr, Mf, 'pse', boost=4.0, band_eq=6, verbose=True)
print("   border report:", {k: (round(v[0], 3), round(v[1], 3)) for k, v in L3.border_report(Mf, D3['Kt']).items()})
for nm, D in (('t2_pse_border', D2), ('t3_pse_border_beq', D3)):
    Kt = D['Kt']; bp = D['muz'] - Kt @ mv_rep
    L.save_candidate('/work/%s.npz' % nm, Kt, bp)
    print(nm, "noise sd mean %.3f" % np.sqrt(L3.var_(Kt, Mf['Dn'])).mean(), "|Kt| mean %.2f" % np.linalg.norm(Kt, axis=1).mean(), " a_ac mean %.3f" % D['a_ac'].mean())
np.savez('/work/designs_eta3.npz', Kt2=D2['Kt'], Kt3=D3['Kt'])
