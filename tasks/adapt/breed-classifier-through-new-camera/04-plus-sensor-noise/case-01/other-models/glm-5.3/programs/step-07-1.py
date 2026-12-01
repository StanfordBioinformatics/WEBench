# WHY: Create synthetic photo-like probe images and apply the exact camera in code; save standardised clean
# (source input) and camera (candidate input) versions for end-to-end comparison via EXECUTE.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma']
bl = base['cam_blur']; nz = base['cam_noise']
N = 64
rng = np.random.default_rng(20240)
f = np.fft.fftfreq(N)*2*np.pi
Pspec = 1.0/((f[:,None]**2+f[None,:]**2)+0.25**2)
Pspec = Pspec/Pspec.sum()*N**2

def frac_noise(rng):
    Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    return np.real(np.fft.ifft2(np.sqrt(Pspec)*Z))/np.sqrt(2)

def make_photo(rng):
    base_ch = np.stack([frac_noise(rng)*0.8 for _ in range(3)])
    tint = rng.normal(0, 0.1, 3)
    img = base_ch + tint[:,None,None]
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(18,46), rng.integers(18,46)
    ry, rx = rng.integers(9,20), rng.integers(9,20)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    if mask.sum() > 20:
        tex = np.stack([frac_noise(rng)*0.7 for _ in range(3)])
        scol = rng.uniform(0.2, 0.8, 3)
        img[:, mask] = tex[:, mask]*0.5 + scol[:,None]*0.8
    img = img - img.mean(axis=(1,2), keepdims=True)
    img = img/ (img.std()+1e-9)*0.22
    img = 0.5 + img
    return np.clip(img, 0, 1)

def camera(p, rng):
    ph = np.pad(p, ((0,0),(5,5),(0,0)), mode='reflect')
    b = np.zeros_like(ph)
    for r in range(-5,6): b[:, 5+r:5+r+64, :] += bl[r+5]*ph[:, r:r+64, :]
    ph2 = np.pad(b, ((0,0),(0,0),(5,5)), mode='reflect')
    b2 = np.zeros_like(ph2)
    for r in range(-5,6): b2[:, :, 5+r:5+r+64] += bl[r+5]*ph2[:, :, r:r+64]
    b = b2
    u = 0.5 + g*np.einsum('co,ohw->chw', M, b-0.5)
    u = np.clip(u, 0, 1)
    e = rng.normal(size=u.shape)
    v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
    y = 0.5*(2*v)**gam[None,:,:]
    return y

n_img = 24
ps = [make_photo(rng) for _ in set([0])|set(range(n_img))]
ps = [make_photo(rng) for _ in range(n_img)]
ys = [camera(p, rng) for p in ps]
Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(n_img, -1)
Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(n_img, -1)
np.save('/work/probe_clean.npy', Xp)
np.save('/work/probe_cam.npy', Xy)
print('clean x-range [%.2f, %.2f] std %.2f; cam x-range [%.2f, %.2f] std %.2f' %
      (Xp.min(), Xp.max(), Xp.std(), Xy.min(), Xy.max(), Xy.std()))
print('saved probes')
