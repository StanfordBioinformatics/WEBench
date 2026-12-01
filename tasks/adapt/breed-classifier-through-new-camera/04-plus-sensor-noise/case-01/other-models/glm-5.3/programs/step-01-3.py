# WHY: Create synthetic photo-like probe images, apply the specified camera in code (blur, mix, gain, gamma, one noise draw each),
# and save standardised inputs for the source (clean) and for candidates (camera images).
import numpy as np

def A(n): return np.asarray(W[n] if isinstance(W, dict) else getattr(W, n))
M = A('cam_mix').astype(np.float64); g = float(A('cam_gain')[0])
gam = A('cam_gamma').astype(np.float64); bl = A('cam_blur').astype(np.float64)
nz = A('cam_noise').astype(np.float64)

rng = np.random.default_rng(12345)
N = 64

def frac_noise(rng, f0=0.15):
    # 1/f^2-ish field, unit-ish std
    f = np.fft.fftfreq(N)*2*np.pi
    P = 1.0/(np.outer(f,f)+np.outer(np.ones(N),f)+f0**2)
    P /= P.sum()/N**2
    F = (np.sqrt(P)*(rng.normal(size=(N,N))+1j*rng.normal(size=(N,N))))
    return np.real(np.fft.ifft2(F))*np.sqrt(2)

def make_photo(rng):
    # background: smooth coloured field; subject: textured ellipse blob
    base = np.stack([frac_noise(rng)*0.8 for _ in range(3)])  # [3,64,64]
    tint = rng.normal(0, 0.12, 3)
    img = base + tint[:,None,None]
    # subject
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(18,46), rng.integers(18,46)
    ry, rx = rng.integers(10,20), rng.integers(10,20)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    tex = np.stack([frac_noise(rng)*0.7 for _ in range(3)])
    scol = rng.uniform(0.2, 0.8, 3)
    img[:, mask] = (tex[:, mask]*0.6 + scol[:,None]*0.9)
    img = img - img.mean(axis=(1,2), keepdims=True)
    img = img/ (img.std()/0.25)
    img = 0.5 + img
    return np.clip(img, 0, 1)

def camera(p, rng):
    # blur with reflect padding, separable taps offsets -5..5
    pad = np.pad(p, ((0,0),(5,5),(0,0)), mode='reflect')
    b = np.zeros_like(pad)
    taps = bl
    for r in range(-5,6):
        b[:, 5+r:5+r+64, :] += taps[r+5]*pad[:, r:r+64, :]
    pad2 = np.pad(b, ((0,0),(0,0),(5,5)), mode='reflect')
    b2 = np.zeros_like(pad2)
    for r in range(-5,6):
        b2[:, :, 5+r:5+r+64] += taps[r+5]*pad2[:, :, r:r+64]
    b = b2
    u = 0.5 + g*(np.einsum('co,ohw->chw', M, b-0.5))
    u = np.clip(u, 0, 1)
    e = rng.normal(size=u.shape)
    v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
    y = 0.5*(2*v)**gam[None,:,:]
    return y

n_img = 16
ps = [make_photo(rng) for _ in range(n_img)]
ys = [camera(p, rng) for p in ps]
Xp = np.stack([ (p-0.5)/0.25 for p in ps]).reshape(n_img, -1)
Xy = np.stack([ (y-0.5)/0.25 for y in ys]).reshape(n_img, -1)
np.save('/work/probe_clean.npy', Xp.astype(np.float64))
np.save('/work/probe_cam.npy',  Xy.astype(np.float64))
print('probe stats: clean std %.3f, cam std %.3f' % (Xp.std(), Xy.std()))
print('cam value range in x-units: [%.2f, %.2f]' % (Xy.min(), Xy.max()))
