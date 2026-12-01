# WHY: Expand the prior library and select the pooled LS conv1 fit by leave-one-out
# cross-prior validation: for a candidate theta built without prior k, its MSE on prior k is
# theta^T C_k theta - 2 theta^T D_k + const (per-prior normal equations). This uses only
# weight-derived targets and prior second-order statistics - no network behavior.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

def A(n): return np.asarray(W[n], dtype=np.float64)
kb = A('cam_blur'); gn = A('cam_gain')[0]; gam = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')
W1 = A('conv1_w'); B1 = A('conv1_b')
src = {n: A(n) for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
        'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def camera(P, E):
    B = np.empty_like(P)
    for c in range(3):
        t = convolve1d(P[:,c], kb, axis=1, mode='mirror')
        B[:,c] = convolve1d(t, kb, axis=2, mode='mirror')
    U = 0.5 + gn*np.einsum('ij,njhw->nihw', Mx, B-0.5)
    V = np.clip(U + E*np.sqrt(s0**2 + s1**2*U), 0, 1)
    Y = 0.5*(2.0*V)**gam[None,:,None,None]
    return Y

def colored(rng, beta):
    wh = rng.normal(size=(64,64))
    F = np.fft.rfft2(wh)
    fy = np.fft.fftfreq(64)*64; fx = np.fft.rfftfreq(64)*64
    mag = 1.0/np.maximum(np.hypot(fy[:,None],fx[None,:]), 1.0)**beta
    f = np.fft.irfft2(F*mag, s=(64,64))
    return f/(f.std()+1e-12)

FUR = np.array([[0.92,0.90,0.87],[0.88,0.78,0.62],[0.72,0.52,0.30],[0.45,0.30,0.18],
                [0.13,0.11,0.10],[0.55,0.53,0.50],[0.85,0.55,0.22],[0.80,0.68,0.55],
                [0.30,0.28,0.32],[0.65,0.60,0.50],[0.25,0.20,0.15],[0.95,0.93,0.90],
                [0.60,0.45,0.35],[0.40,0.42,0.50],[0.75,0.70,0.65]])
BGCOL = np.array([[0.35,0.55,0.25],[0.45,0.65,0.35],[0.55,0.65,0.75],[0.65,0.75,0.85],
                  [0.80,0.75,0.60],[0.50,0.40,0.30],[0.30,0.35,0.45],[0.60,0.55,0.50]])

def gen_pet(n, rng, variant):
    out = np.zeros((n,3,64,64))
    yy, xx = np.mgrid[0:64,0:64]
    for i in range(n):
        if rng.random()<0.5:
            bb = BGCOL[rng.integers(len(BGCOL))]*rng.uniform(0.6,1.3)
        else:
            hue = rng.uniform(0,2*np.pi); lum = rng.uniform(0.08,0.9); sat = rng.uniform(0.03,0.5)
            bb = np.clip(lum + sat*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
        bb = np.clip(bb, 0.02, 0.98)
        bg = bb[:,None,None] + np.stack([colored(rng, rng.uniform(1.1,1.7))*rng.uniform(0.02,0.12) for _ in range(3)])
        mask = np.zeros((64,64))
        for _ in range(1 if rng.random()<0.6 else 2):
            cy, cx = 32+rng.uniform(-10,10), 32+rng.uniform(-10,10)
            ry, rx = rng.uniform(10,30), rng.uniform(10,30)
            th = rng.uniform(0,np.pi)
            Xr = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); Yr = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
            if variant==0:
                m = np.clip(1.0 - ((Xr/rx)**2 + (Yr/ry)**2), 0, 1)
            else:
                m = np.clip(1.0 - (np.abs(Xr)/rx)**1.5 - (np.abs(Yr)/ry)**1.5, 0, 1)
            mask = np.maximum(mask, m)
        mask = np.clip(gaussian_filter(mask, rng.uniform(0.8,2.5)), 0, 1)
        fc = FUR[rng.integers(len(FUR))] * rng.uniform(0.8,1.2); fc = np.clip(fc, 0.02, 0.98)
        a = rng.uniform(0.3,1.2); b_ = rng.uniform(2.0,6.0)
        st = gaussian_filter(rng.normal(size=(64,64)), (a,b_)) + 0.5*gaussian_filter(rng.normal(size=(64,64)), (a*0.5, b_*0.5))
        st = st/np.maximum(np.abs(st).std(),1e-6)*rng.uniform(0.03,0.14)
        fine = rng.normal(size=(64,64))*rng.uniform(0.01,0.06)
        shading = colored(rng, rng.uniform(1.2,1.8))*rng.uniform(0.04,0.16)
        if variant==1:
            patch = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(4,9))
            pm = gaussian_filter((patch > np.quantile(patch, rng.uniform(0.3,0.7))).astype(float), rng.uniform(1,3))
            fc2 = np.clip(FUR[rng.integers(len(FUR))]*rng.uniform(0.8,1.2), 0.02, 0.98)
            base_c = fc[:,None,None]*(1-pm) + fc2[:,None,None]*pm
        else:
            base_c = fc[:,None,None]
        sub = base_c*(1.0 + st + fine) + shading
        img = bg*(1-mask) + sub*mask
        if rng.random()<0.35:
            hy, hx = rng.integers(5,59,2); r = rng.uniform(2,6)
            img = img + (np.exp(-(((yy-hy)**2+(xx-hx)**2)/(2*r*r)))*rng.uniform(0.1,0.5))[None]
        img = img*rng.uniform(0.85,1.12)
        out[i] = np.clip(img, 0, 1)
    return out

def base_scene(rng, lum_lo, lum_hi, sat_hi, beta, tex_rng, nedge):
    lum = rng.uniform(lum_lo, lum_hi); sat = rng.uniform(0, sat_hi); hue = rng.uniform(0, 2*np.pi)
    base = np.clip(lum + sat*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
    L = colored(rng, beta)*rng.uniform(0.08,0.25)
    for _ in range(nedge):
        sm = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(0.6,1.5))
        L = L + 0.6*np.tanh((sm+sm.T)/rng.uniform(0.3,1.0))*rng.uniform(-0.4,0.4)
    L = L - L.mean()
    texn = rng.normal(size=(64,64))*rng.uniform(*tex_rng)*(0.4+0.6*np.clip(np.abs(L),0,1))
    return base, L, texn

def gen_generic(n, rng, kind):
    out = np.zeros((n,3,64,64))
    for i in range(n):
        if kind=='bal':  base,L,texn = base_scene(rng,0.2,0.8,0.5,1.0,(0.02,0.05),3)
        elif kind=='smo': base,L,texn = base_scene(rng,0.25,0.75,0.35,1.6,(0.0,0.02),2)
        elif kind=='fur': base,L,texn = base_scene(rng,0.2,0.8,0.5,0.8,(0.04,0.11),4)
        elif kind=='hitex': base,L,texn = base_scene(rng,0.15,0.9,0.6,0.6,(0.06,0.14),4)
        elif kind=='dark': base,L,texn = base_scene(rng,0.05,0.35,0.4,1.1,(0.02,0.08),3)
        elif kind=='bright': base,L,texn = base_scene(rng,0.55,1.0,0.4,1.1,(0.02,0.08),3)
        else: base,L,texn = base_scene(rng,0.1,0.95,0.6,1.2,(0.0,0.08),3)
        chans = [base[c] + L + texn + colored(rng,1.3)*rng.uniform(0,0.06) for c in range(3)]
        out[i] = np.clip(np.stack(chans), 0, 1)
    return out

from numpy.lib.stride_tricks import sliding_window_view
def windows(X):
    Xp = np.pad(X, ((0,0),(0,0),(1,1),(2,2)))
    V = sliding_window_view(Xp, (3,5), axis=(2,3))
    return V[:, :, 1::2, 2::2].transpose(0,2,3,1,4,5).reshape(-1,45)

def target_Z(Fp):
    Zt = np.tile(B1, (Fp.shape[0],1))
    for kh in range(3):
        for kw in range(5):
            col = Fp[:, [i*15+kh*5+kw for i in range(3)]]
            Zt = Zt + col @ W1[:, :, kh, kw].T
    return Zt

kinds = [('petA',0),('petB',1)]
generics = ['bal','fur','hitex','wide','smo','dark','bright']
per = {}
for name, v in kinds:
    rng = np.random.default_rng(555 if v==0 else 777)
    P = gen_pet(384, rng, v); E = rng.normal(size=P.shape)
    Y = camera(P.copy(), E)
    Dc = np.hstack([windows(4*Y-2), np.ones((384*1024,1))])
    Zt = target_Z(windows(4*P-2))
    per[name] = (Dc.T@Dc, Dc.T@Zt, (Zt**2).sum()/Dc.shape[0])
    print(name, "done")
for kind in generics:
    rng = np.random.default_rng(1000 + len(kind)*7)
    P = gen_generic(256, rng, kind); E = rng.normal(size=P.shape)
    Y = camera(P.copy(), E)
    Dc = np.hstack([windows(4*Y-2), np.ones((256*1024,1))])
    Zt = target_Z(windows(4*P-2))
    per[kind] = (Dc.T@Dc, Dc.T@Zt, (Zt**2).sum()/Dc.shape[0])
    print(kind, "done")

np.save('/work/prior_names.npy', np.array(list(per.keys())))
Cs = np.stack([per[k][0] for k in per]); Ds = np.stack([per[k][1] for k in per])
Zs = np.array([per[k][2] for k in per])
np.save('/work/Cs.npy', Cs); np.save('/work/Ds.npy', Ds); np.save('/work/Znorms.npy', Zs)
print("normal equations saved:", Cs.shape)

def mse_on(Th, k):
    C, D, zn = per[k][0], per[k][1], per[k][2]
    return float(Th @ C @ Th - 2*Th @ D + zn)

def solve(weights, ridge_rel):
    C = sum(w*per[k][0] for k,w in weights.items())
    D = sum(w*per[k][1] for k,w in weights.items())
    C = C + ridge_rel*np.trace(C)/46*np.eye(46)
    return np.linalg.solve(C, D)

names = list(per.keys())
# candidate pooling schemes
schemes = {
 'petdom': {'petA':1.0,'petB':1.0,'bal':0.3,'fur':0.3,'hitex':0.3,'wide':0.3,'smo':0.15},
 'equal':  {k:1.0 for k in names},
 'mix':    {'petA':0.6,'petB':0.6,'bal':0.6,'fur':0.6,'hitex':0.6,'wide':0.6,'smo':0.4,'dark':0.6,'bright':0.6},
}
for rname, rr in [('r0',0.0),('r1',1e-4),('r2',1e-3)]:
    for sname, wt in schemes.items():
        wt2 = dict(wt)
        for k in ['dark','bright']:
            wt2.setdefault(k, 0.3)
        Th = solve(wt2, rr)
        # LOO-style: MSE of this theta on each prior (normalized by target variance)
        rows = []
        for k in names:
            m = mse_on(Th, k)
            rows.append(np.sqrt(m/ (per[k][2])) )
        print(f"{sname:8s} {rname}: rms-ratio per prior:", " ".join(f"{x:.3f}" for x in rows),
              " | mean %.4f max %.4f" % (np.mean(rows), np.max(rows)))
