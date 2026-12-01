# WHY: build two refinements of the windowed PSE design (per-unit band-power equalisation; AC-weighted noise coring) as no-gamma diagnostic candidates and full-camera candidates (weights + camera equations + prior only)
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L, camlib3 as L3
from scipy.optimize import least_squares, brentq
np.set_printoptions(precision=3, suppress=True, linewidth=230)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
Mf = L3.model(pr, 'full')
Rpp, Rvv, Dn = Mf['Rpp'], Mf['Rvv'], Mf['Dn']
K = L.SRC['conv1_w'].reshape(32, 45); b = L.SRC['conv1_b']
Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45); Kac = K - Kdc
muz = K @ np.repeat(Mf['mp'], 15) + b; varz = L3.var_(K, Rpp)
centers = (0.4, 1.2, 2.0, 2.8); edges = [0.0, 0.8, 1.6, 2.4, 5.0]; N = 128
gA = np.array([0.842, 1.797, 3.405, 0.496])
# ---------- pieces of design A (global gains), DC and AC parts kept separate
QA = L3.pse_Q2(pr, Mf, gains=gA, centers=centers)
Pdc = L3.solve_avg(Kdc, QA, Rvv, 4.0); Pac = L3.solve_avg(Kac, QA, Rvv, 4.0)
vd = L3.var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(L3.var_(Pdc, Rvv), 1e-12)), 1.0); a_ac = np.sqrt(L3.var_(Kac, Rpp)/L3.var_(Pac, Rvv))
KdcA = a_dc[:, None]*Pdc; KacA = a_ac[:, None]*Pac; KtA = KdcA + KacA
print("design A reproduced: max diff vs saved", np.abs(KtA - np.load('/work/Kt_A.npy')).max())
# ---------- X2: AC-weighted coring on top of A
def core(KdcP, KacP, c):
    w_ac = L3.var_(Kac, Rpp)/varz
    msrc = L3.relu_mean(muz, np.sqrt(varz)); f = np.ones(32); theta = np.zeros(32); Kt = np.zeros((32, 45))
    for k in range(32):
        def parts(fk):
            w = KdcP[k] + fk*KacP[k]; return w, np.sqrt(w @ Rvv @ w), c*w_ac[k]*np.sqrt(w @ Dn @ w)
        def gap(fk):
            w, sd, th = parts(fk); return L3.relu_mean(muz[k]-th, sd) - msrc[k]
        f[k] = brentq(gap, 1.0, 10.0) if gap(1.0) < 0 else 1.0
        Kt[k], _, theta[k] = parts(f[k])
    return Kt, theta, f
KtC, thC, fC = core(KdcA, KacA, 0.75)
print("coring c=0.75: theta", thC, "\n   AC gain f", fC)
# ---------- X3: per-unit band-power equalisation of the AC part
S, H, A, Sp, Qv = L3.spectral(pr, Mf, N)
w = 2*np.pi*np.fft.fftfreq(N); wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2 + wy**2)
bands = [(rad >= edges[i]) & (rad < edges[i+1]) for i in range(4)]
def ft(Kx):
    pad = np.zeros((Kx.shape[0], 3, N, N)); Kr = Kx.reshape(-1, 3, 3, 5)
    for a in range(3):
        for bb in range(5):
            pad[:, :, (a-1) % N, (bb-2) % N] = Kr[:, :, a, bb]
    return np.fft.fft2(pad)
Fb = []
for bi in range(4):
    e = np.zeros(4); e[bi] = 1.0
    Fb.append(L3.solve_avg(Kac, L3.pse_Q2(pr, Mf, gains=e, centers=centers), Rvv, 4.0))
Fb = np.stack(Fb)                                   # [4,32,45]
FT = np.stack([ft(Fb[bi]) for bi in range(4)])      # [4,32,3,N,N]
FQ = np.einsum('bkchw,hwcd->bkdhw', FT, Qv)
Pi = np.zeros((32, 4, 4, 4))                        # [unit, band j, b, b']
for j in range(4):
    m = bands[j]
    Pi[:, j] = np.real(np.einsum('bkdm,ekdm->kbe', FQ[:, :, :, m], np.conj(FT[:, :, :, m])))/N**2
Fs = ft(Kac); Ps = np.stack([np.real(np.einsum('kcm,mcd,kdm->k', Fs[:, :, m], Sp[m], np.conj(Fs[:, :, m])))/N**2 for m in bands], 1)   # [32,4]
G = np.zeros((32, 4))
for k in range(32):
    wk = Ps[k]/Ps[k].sum()
    def res(h):
        g = np.exp(h); Pa = np.array([g @ Pi[k, j] @ g for j in range(4)])
        r = np.sqrt(wk[:3])*(np.log(Pa[:3]) - np.log(Ps[k, :3]))
        top = np.sqrt(wk[3])*max(0.0, np.log(Pa[3]) - np.log(Ps[k, 3]) - np.log(1.5))
        return np.concatenate([r, [top], 0.05*(h - np.log(gA*a_ac[k]))])
    sol = least_squares(res, np.log(gA*a_ac[k]))
    G[k] = np.exp(sol.x)
KacU = np.einsum('kb,bkj->kj', G, Fb); KtU = KdcA + KacU
Pa = np.stack([np.einsum('kb,kbe,ke->k', G, Pi[:, j], G) for j in range(4)], 1)
print("per-unit gains: median", np.median(G, 0), " min", G.min(0), " max", G.max(0))
print("per-unit AC band ratio after per-unit eq: band0 [%.2f..%.2f] band1 [%.2f..%.2f] band2 [%.2f..%.2f] band3 [%.2f..%.2f]" % tuple(x for j in range(4) for x in ((Pa[:, j]/Ps[:, j]).min(), (Pa[:, j]/Ps[:, j]).max())))
PaA = np.stack([np.einsum('b,kbe,e->k', gA, Pi[:, j], gA)*a_ac**2 for j in range(4)], 1)
print("   (design A AC band ratios: band1 [%.2f..%.2f] band2 [%.2f..%.2f] band3 [%.2f..%.2f])" % ((PaA[:, 1]/Ps[:, 1]).min(), (PaA[:, 1]/Ps[:, 1]).max(), (PaA[:, 2]/Ps[:, 2]).min(), (PaA[:, 2]/Ps[:, 2]).max(), (PaA[:, 3]/Ps[:, 3]).min(), (PaA[:, 3]/Ps[:, 3]).max()))
print("total variance ratio adapted/source per unit (U):", L3.var_(KtU, Rvv)/varz)
print("noise sd mean: A %.3f  U %.3f  C %.3f" % (np.sqrt(L3.var_(KtA, Dn)).mean(), np.sqrt(L3.var_(KtU, Dn)).mean(), np.sqrt(L3.var_(KtC, Dn)).mean()))
print("border report U:", {k_: (round(v[0], 3), round(v[1], 3)) for k_, v in L3.border_report(Mf, KtU).items()})
mv_rep = np.repeat(Mf['mv'], 15)
for nm, Kt, th in (('x2_core', KtC, thC), ('x3_unit', KtU, np.zeros(32))):
    L.save_candidate('/work/%s_lin.npz' % nm, Kt, muz - th - Kt @ mv_rep)                 # no-gamma diagnostic
    De = dict(Kt=Kt, theta=th, muz=muz, varz=varz, K=K)
    al, be_ = L3.linearize(Mf, De, cond=True); Kp, bp = L3.assemble(Mf, De, al, be_)
    L.save_candidate('/work/%s_cond.npz' % nm, Kp, bp)                                   # full camera
    np.save('/work/Kt_%s.npy' % nm, Kt); np.save('/work/th_%s.npy' % nm, th)
print("saved")
