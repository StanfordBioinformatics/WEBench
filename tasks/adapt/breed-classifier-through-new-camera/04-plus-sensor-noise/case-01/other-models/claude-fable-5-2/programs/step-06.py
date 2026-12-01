# WHY: (1) finalise synthetic test photos + camera images, (2) build analytic conv1 candidates from weights + camera equations + prior (no network run), (3) prepare image-domain restored inputs (Wiener / PSE) as diagnostic inputs for the source via EXECUTE
import numpy as np, sys
sys.path.insert(0, '/work')
s = open('/work/synth.py').read()
s = s.replace("img = np.clip(img, 0, None)*rng.uniform(0.75, 1.3)", "img = np.clip(img, 0, None)*rng.uniform(0.7, 1.15)")
open('/work/synth.py', 'w').write(s)
lib2 = r'''
import numpy as np, sys
sys.path.insert(0, '/work')
import camlib as L
from scipy.stats import norm
from scipy.optimize import brentq

def var_(A, R): return np.einsum('ki,ij,kj->k', A, R, A)
def relu_mean(mu, sd): return mu*norm.cdf(mu/sd) + sd*norm.pdf(mu/sd)

def make(R, policy='mmse', c=0.0, ac_only_core=False):
    """R = camlib.build(prior). policies: mmse | vm (scalar variance match) | vmac (DC/AC split, each variance-matched)"""
    K = R['K']; Gm = R['Gm']; Rpp, Ryy = R['Rpp'], R['Ryy']
    Dn = np.kron(np.diag(R['D']), np.eye(15))
    b = L.SRC['conv1_b']
    mp_rep = np.repeat(R['mp'], 15); my_rep = np.repeat(R['my'], 15)
    Kdc = np.repeat(K.reshape(32, 3, 15).mean(2, keepdims=True), 15, axis=2).reshape(32, 45)
    Kac = K - Kdc
    Pdc = Kdc @ Gm; Pac = Kac @ Gm
    muz = K @ mp_rep + b
    varz = var_(K, Rpp)
    info = {}
    if policy == 'mmse':
        Kpp = K @ Gm; a_ac = np.ones(32); a_dc = np.ones(32)
    elif policy == 'vm':
        a = np.sqrt(varz/var_(K @ Gm, Ryy)); Kpp = a[:, None]*(K @ Gm); a_ac = a; a_dc = a
    elif policy == 'vmac':
        vd = var_(Kdc, Rpp); a_dc = np.where(vd > 1e-8, np.sqrt(vd/np.maximum(var_(Pdc, Ryy), 1e-12)), 1.0)
        a_ac = np.sqrt(var_(Kac, Rpp)/var_(Pac, Ryy))
        Kpp = a_dc[:, None]*Pdc + a_ac[:, None]*Pac
    theta = np.zeros(32); f = np.ones(32)
    if c > 0:
        msrc = relu_mean(muz, np.sqrt(varz))
        for k in range(32):
            def filt(fk): return a_dc[k]*Pdc[k] + fk*a_ac[k]*Pac[k]
            def gap(fk):
                w = filt(fk); sd = np.sqrt(w @ Ryy @ w); th = c*np.sqrt(w @ Dn @ w)
                return relu_mean(muz[k]-th, sd) - msrc[k]
            fk = brentq(gap, 1.0, 20.0) if gap(1.0) < 0 else 1.0
            w = filt(fk); Kpp[k] = w; theta[k] = c*np.sqrt(w @ Dn @ w); f[k] = fk
    bp = muz - Kpp @ my_rep - theta
    info.update(a_ac=a_ac, a_dc=a_dc, theta=theta, f=f, noise_sd=np.sqrt(var_(Kpp, Dn)), sd=np.sqrt(var_(Kpp, Ryy)), sdz=np.sqrt(varz), muz=muz)
    return Kpp, bp, info
'''
open('/work/camlib2.py', 'w').write(lib2)
import importlib, synth, camlib as L, camlib2 as L2
importlib.reload(synth)
np.set_printoptions(precision=3, suppress=True, linewidth=220)
# ---- test set: even index detail=1.0, odd index detail=1.6
rng = np.random.default_rng(424242)
N = 256
P = np.stack([synth.make_photo(rng, detail=(1.0 if i % 2 == 0 else 1.6)) for i in range(N)], 0)
rng2 = np.random.default_rng(999)
Y = np.zeros_like(P); V = np.zeros_like(P)
for i in range(N):
    Y[i], V[i], _, _ = synth.camera(P[i], rng2)
XP = ((P-0.5)/0.25).astype(np.float32); XY = ((Y-0.5)/0.25).astype(np.float32); XV = ((V-0.5)/0.25)
np.savez('/work/test_data.npz', P=P, Y=Y, V=V)
np.save('/work/XP.npy', XP); np.save('/work/XY.npy', XY)
Xi = XP - XP.mean((2, 3), keepdims=True)
l1 = (Xi[:, :, :, :-1]*Xi[:, :, :, 1:]).mean((1, 2, 3))/(Xi**2).mean((1, 2, 3))
np.save('/work/lag1.npy', l1)
print("P mean", P.mean((0, 2, 3)), "std", P.std((0, 2, 3)), "frac>0.98", (P > 0.98).mean(), "frac<0.02", (P < 0.02).mean())
print("lag1 per-image pct even(detail 1.0):", np.percentile(l1[0::2], [10, 50, 90]), " odd(detail 1.6):", np.percentile(l1[1::2], [10, 50, 90]))
# ---- candidates (prior eta=3.0)
pr = dict(L.DEFAULT_PRIOR); pr['eta'] = 3.0
R = L.build(pr)
for name, pol, c in (('c1_mmse', 'mmse', 0.0), ('c2_vm', 'vm', 0.0), ('c3_vmac', 'vmac', 0.0), ('c4_vmac_core1', 'vmac', 1.0)):
    Kpp, bp, info = L2.make(R, pol, c)
    L.save_candidate('/work/%s.npz' % name, Kpp, bp)
    print(name, "\n a_ac", info['a_ac'], "\n theta", info['theta'], "\n f", info['f'], "\n noise_sd", info['noise_sd'], "\n sd", info['sd'], "\n bias", bp)
# ---- image-domain diagnostics: Wiener and PSE restoration with exact gamma inversion (inputs for the SOURCE)
gM = L.G*L.M; C = R['C']; mp = R['mp']
def restore(xv, mode, eta=3.0, omega0=2*np.pi/64, pad=16):
    xc = xv - (gM @ mp)[:, None, None]
    xpad = np.pad(xc, ((0, 0), (pad, pad), (pad, pad)), mode='reflect'); n = 64+2*pad
    w = 2*np.pi*np.fft.fftfreq(n); wy, wx = np.meshgrid(w, w, indexing='ij')
    S = (omega0**2 + wx**2 + wy**2)**(-eta/2.0); S = S/S.mean()
    offs = np.arange(-5, 6); h1 = np.array([np.sum(L.BL*np.cos(o*offs)) for o in w]); H = h1[:, None]*h1[None, :]
    ubar = 0.5 + 0.25*(gM @ mp); Nn = np.diag((L.NZ[0]**2 + L.NZ[1]**2*ubar)/0.0625)
    X = np.fft.fft2(xpad)
    A = H[:, :, None, None]*gM[None, None]
    Sp = S[:, :, None, None]*C[None, None]
    Q = A @ Sp @ np.swapaxes(A, -1, -2) + Nn[None, None]
    if mode == 'wiener':
        Wm = Sp @ np.swapaxes(A, -1, -2) @ np.linalg.inv(Q)
    else:
        ev, evec = np.linalg.eigh(Q); Qmh = (evec/np.sqrt(ev)[..., None, :]) @ np.swapaxes(evec, -1, -2)
        ec, vc = np.linalg.eigh(C); Ch = (vc*np.sqrt(ec)) @ vc.T; C32 = (vc*ec**1.5) @ vc.T
        Sph = np.sqrt(S)[:, :, None, None]*Ch[None, None]; Sp32 = (S**1.5)[:, :, None, None]*C32[None, None]
        Bm = Qmh @ A @ Sp32
        Lm, sg, Rt = np.linalg.svd(Bm)
        Um = np.swapaxes(Rt, -1, -2) @ np.swapaxes(Lm, -1, -2)
        Wm = Sph @ Um @ Qmh
    out = np.real(np.fft.ifft2(np.einsum('hwij,jhw->ihw', Wm, X)))
    return out[:, pad:pad+64, pad:pad+64] + mp[:, None, None]
idx = np.arange(16)
XW = np.stack([restore(XV[i], 'wiener') for i in idx]).astype(np.float32)
XS = np.stack([restore(XV[i], 'pse') for i in idx]).astype(np.float32)
np.save('/work/r1_xp.npy', XP[idx]); np.save('/work/r1_xy.npy', XY[idx]); np.save('/work/r1_wien.npy', XW); np.save('/work/r1_pse.npy', XS)
print("restoration RMS error (standardized) wiener:", np.sqrt(((XW-XP[idx])**2).mean()), " pse:", np.sqrt(((XS-XP[idx])**2).mean()),
      " blurred-noisy exact-unmix:", np.sqrt(((np.einsum('cd,ndhw->nchw', np.linalg.inv(gM), XV[idx]) - XP[idx])**2).mean()))
print("std of XP, XW, XS:", XP[idx].std(), XW.std(), XS.std(), " max abs:", np.abs(XW).max(), np.abs(XS).max())
