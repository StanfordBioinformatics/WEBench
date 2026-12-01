# WHY: Build a colorful structured pet-photo prior and pooled least-squares conv1-operator fits.
# Per-prior normal equations (C=46x46, D=46x32) are accumulated separately so that any prior
# weighting can be combined linearly afterwards. Targets are the source conv1 operator applied
# to the photograph (weight-derived), designs are 3x5 windows of the exact camera image.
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
                [0.30,0.28,0.32],[0.65,0.60,0.50]])

def gen_petc(n, rng):
    out = np.zeros((n,3,64,64))
    yy, xx = np.mgrid[0:64,0:64]
    for i in range(n):
        # --- background: colored, textured
        hue = rng.uniform(0,2*np.pi); lum = rng.uniform(0.08,0.85); sat = rng.uniform(0.03,0.45)
        bb = np.clip(lum + sat*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
        bg = bb[:,None,None] + np.stack([colored(rng, rng.uniform(1.1,1.6))*rng.uniform(0.02,0.10) for _ in range(3)])
        # --- subject mask (1-2 ellipses)
        mask = np.zeros((64,64))
        nsub = 1 if rng.random()<0.6 else 2
        for _ in range(nsub):
            cy, cx = 32+rng.uniform(-8,8), 32+rng.uniform(-8,8)
            ry, rx = rng.uniform(12,28), rng.uniform(12,28)
            th = rng.uniform(0,np.pi)
            Xr = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); Yr = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
            mask = np.maximum(mask, np.clip(1.0 - ((Xr/rx)**2 + (Yr/ry)**2), 0, 1))
        mask = np.clip(gaussian_filter(mask, rng.uniform(0.8,2.2)), 0, 1)
        # --- subject: fur colour + directional streaks + fine texture
        fc = FUR[rng.integers(len(FUR))] * rng.uniform(0.85,1.15)
        fc = np.clip(fc, 0.02, 0.98)
        dirn = rng.uniform(0, np.pi)
        st = gaussian_filter(rng.normal(size=(64,64)), (rng.uniform(0.3,0.9), rng.uniform(2.0,5.0)))
        st = np.roll(st, 0, axis=(0,1))
        st = st/np.maximum(np.abs(st).std(),1e-6)*rng.uniform(0.03,0.13)
        fine = rng.normal(size=(64,64))*rng.uniform(0.01,0.05)
        shading = colored(rng, rng.uniform(1.2,1.8))*rng.uniform(0.04,0.15)
        sub = fc[:,None,None]*(1.0 + st + fine) + shading
        img = bg*(1-mask) + sub*mask
        # occasional highlight blob
        if rng.random()<0.35:
            hy, hx = rng.integers(5,59,2)
            r = rng.uniform(2,6)
            blob = np.exp(-(((yy-hy)**2+(xx-hx)**2)/(2*r*r)))*rng.uniform(0.1,0.5)
            img = img + blob[None]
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

def gen_prior(n, rng, kind):
    if kind=='petc': return gen_petc(n, rng)
    out = np.zeros((n,3,64,64))
    for i in range(n):
        if kind=='bal':  base,L,texn = base_scene(rng,0.2,0.8,0.5,1.0,(0.02,0.05),3)
        elif kind=='smo': base,L,texn = base_scene(rng,0.25,0.75,0.35,1.6,(0.0,0.02),2)
        elif kind=='fur': base,L,texn = base_scene(rng,0.2,0.8,0.5,0.8,(0.04,0.11),4)
        elif kind=='hitex': base,L,texn = base_scene(rng,0.15,0.9,0.6,0.6,(0.06,0.14),4)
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

kinds = ['petc','bal','fur','hitex','wide','smo']
per = {}
for kind in kinds:
    rng = np.random.default_rng(2024 + kinds.index(kind)*17)
    n = 384 if kind=='petc' else 256
    P = gen_prior(n, rng, kind)
    E = rng.normal(size=P.shape)
    Y = camera(P.copy(), E)
    D  = windows(4*Y-2)
    Dc = np.hstack([D, np.ones((D.shape[0],1))])
    Zt = target_Z(windows(4*P-2))
    per[kind] = (Dc.T@Dc, Dc.T@Zt)
    Th = np.linalg.solve(*per[kind])
    r = (Dc@Th)-Zt
    print(f"{kind}: resid rms {np.sqrt((r**2).mean()):.4f} target std {Zt.std():.4f} ratio {np.sqrt((r**2).mean())/Zt.std():.3f}")
np.save('/work/per_eqs.npy', np.array([1.0]))  # marker

def combine(weights):
    C = sum(w*per[k][0] for k,w in weights.items())
    Dm = sum(w*per[k][1] for k,w in weights.items())
    Th = np.linalg.solve(C, Dm)
    w = Th[:45].reshape(3,3,5,32).transpose(3,0,1,2); b = Th[45]
    return w, b

variants = {
 'v1': {'petc':1.0},
 'v2': {'petc':1.0,'bal':0.35,'fur':0.35,'hitex':0.35,'wide':0.35,'smo':0.2},
 'v3': {'petc':2.0,'bal':0.5,'fur':0.5,'hitex':0.5,'wide':0.5,'smo':0.3},
 'v4': {'petc':1.0,'fur':0.5,'hitex':0.5},
}
for name, wt in variants.items():
    w, b = combine(wt)
    np.savez(f'/work/{name}.npz', **{**src, 'conv1_w': w.astype(np.float64), 'conv1_b': b.astype(np.float64)})
    print(name, "saved, w absmax %.2f" % np.abs(w).max())

# distance between variants
import itertools
sols = {n: combine(w)[0].ravel() for n,w in variants.items()}
for a,b in itertools.combinations(variants,2):
    print(f"|{a}-{b}|/|{a}| = {np.linalg.norm(sols[a]-sols[b])/np.linalg.norm(sols[a]):.3f}")

# fresh colorful eval set (32 images, unseen seed)
rng = np.random.default_rng(90210)
PE = gen_petc(32, rng)
EE = rng.normal(size=PE.shape)
YE = camera(PE.copy(), EE)
np.save('/work/xpE_0.npy', (4*PE-2)[0:16]); np.save('/work/xpE_1.npy', (4*PE-2)[16:32])
np.save('/work/xyE_0.npy', (4*YE-2)[0:16]); np.save('/work/xyE_1.npy', (4*YE-2)[16:32])
print("eval set: photo std %.3f camera std %.3f" % ((4*PE-2).std(), (4*YE-2).std()))
