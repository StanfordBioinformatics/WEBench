# WHY: Generate a fresh (unseen seed) structured pet-photo eval set (32 images) and camera
# versions, for a final generalization check of cand_eq0 vs final.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

def A(n): return np.asarray(W[n], dtype=np.float64)
kb = A('cam_blur'); gn = A('cam_gain')[0]; gam = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')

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
    fit = np.fft.fftfreq(64)*64; fx = np.fft.rfftfreq(64)*64
    mag = 1.0/np.maximum(np.hypot(fit[:,None],fx[None,:]), 1.0)**beta
    return np.fft.irfft2(np.fft.rfft2(wh)*mag, s=(64,64))/(np.fft.irfft2(np.fft.rfft2(wh)*mag, s=(64,64)).std()+1e-12)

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
        st = gaussian_filter(rng.normal(size=(64,60)), (a,b_))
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
            hy, hx = rng.integers(5,59,2); r = np.uniform(2,6)
            img = img + (np.exp(-(((yy-hy)**2+(xx-hx)**2)/(2*r*r)))*rng.uniform(0.1,0.5))[None]
        img = img*rng.uniform(0.85,1.12)
        out[i] = np.clip(img, 0, 1)
    return out

rng = np.random.default_rng(13579)
P = np.concatenate([gen_pet(16, rng, 0), gen_pet(16, rng, 1)])
E = rng.normal(size=P.shape)
Y = camera(P.copy(), E)
np.save('/work/xpF_0.npy', (4*P-2)[0:16]); np.save('/work/xpF_1.npy', (4*P-2)[16:32])
np.save('/work/xyF_0.npy', (4*Y-2)[0:16]); np.save('/work/xyF_1.npy', (4*Y-2)[16:32])
print("fresh eval saved, photo std %.3f" % (4*P-2).std())
