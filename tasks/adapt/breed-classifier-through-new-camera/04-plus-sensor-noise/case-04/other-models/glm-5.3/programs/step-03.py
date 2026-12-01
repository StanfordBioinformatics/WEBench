# WHY: Build the exact camera simulation from the specification and a synthetic natural-photo ensemble (stated prior: 1/f spectral fields with random brightness/colour statistics). This is specification-level simulation, no network is run. Verify camera invariants (u in [0,1], y range, blur kernel) before using it to design the inverse.
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float); nz = np.asarray(d['cam_noise'], float)
print('blur sum', blur.sum(), 'sym', np.abs(blur-blur[::-1]).max())
var = sum((o*o)*blur[o+5] for o in range(-5,6)); print('blur var', var, 'sigma', np.sqrt(var))

def blur1d(x, k):
    n,H,W = x.shape
    xp = np.pad(x, ((0,0),(5,5),(0,0)), mode='reflect')
    o1 = np.zeros_like(x)
    for o in range(-5,6): o1 += k[o+5]*xp[:, 5+o:5+o+H, :]
    xp = np.pad(o1, ((0,0),(0,0),(5,5)), mode='reflect')
    o2 = np.zeros_like(x)
    for o in range(-5,6): o2 += k[o+5]*xp[:, :, 5+o:5+o+W]
    return o2

def camera(p, rng):
    p = np.asarray(p, float)
    b = np.stack([blur1d(p[:,c], blur) for c in range(3)], 1)     # [n,3,H,W]
    u = 0.5 + G*np.einsum('cd,nchw->ndhw', M, b-0.5) - 0.0
    u = 0.5 + G*(np.einsum('cd,nchw->ndhw', M, b-0.5))
    e = rng.standard_normal(u.shape)
    v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
    y = 0.5*(2*v)**gam[None,:,None,None]
    return y, u, v

def field2d(rng, alpha, size=64):
    f = np.fft.fftfreq(size)
    amp = (f[:,None]**2 + f[None,:]**2 + 1e-12)**(-alpha/2); amp[0,0]=0
    F = amp*(rng.standard_normal((size,size)) + 1j*rng.standard_normal((size,size)))
    x = np.real(np.fft.ifft2(F)); return x/(x.std()+1e-9)

def make_photos(n, rng):
    ps = np.zeros((n,3,64,64))
    for i in range(n):
        m = np.clip(0.5 + 0.15*rng.standard_normal(), 0.12, 0.88)
        if rng.random() < 0.5: m = np.clip(m,0.12,0.88)
        if rng.random() < 0.25: m = rng.uniform(0.68,0.9)
        elif rng.random() < 0.25: m = rng.uniform(0.1,0.34)
        L = field2d(rng, rng.uniform(1.8,2.6)); T = field2d(rng, rng.uniform(0.6,1.1))
        s1 = rng.uniform(0.08,0.35); s2 = rng.uniform(0.02,0.22)
        gray = m + s1*L + s2*T
        a0 = rng.uniform(0.8,1.1)
        a = a0*np.exp(0.08*rng.standard_normal(3))
        cast = 0.05*rng.standard_normal(3)
        for c in range(3):
            ps[i,c] = np.clip(m + a[c]*(gray-m) + cast[c], 0, 1)
    return ps

rng = np.random.default_rng(0)
P = make_photos(550, rng)
print('photo mean %.3f std %.3f min %.3f max %.3f' % (P.mean(), P.std(), P.min(), P.max()))
h,_ = np.histogram(P, bins=10, range=(0,1)); print('hist', (h/h.sum()).round(3))
y,u,v = camera(P[:20], rng)
print('u range', u.min(), u.max(), '| v range', v.min(), v.max(), '| y range per ch', y.min(), y.max())
print('y mean per ch', y.mean(axis=(0,2,3)))
# constant-image check: mid-grey must stay mid-grey
c = np.full((1,3,64,64), 0.5); y2,u2,v2 = camera(c, np.random.default_rng(1))
print('const 0.5 -> y', y2.mean(axis=(0,2,3)), 'u', u2.mean(), 'v', v2.mean())
np.save('/work/photos_train.npy', P[:400].astype(np.float32))
np.save('/work/photos_diag.npy', P[400:].astype(np.float32))
print('saved')
