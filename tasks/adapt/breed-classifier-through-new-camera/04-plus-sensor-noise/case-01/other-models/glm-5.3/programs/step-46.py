# WHY: Build tie-break probe set G with the most realistic photo statistics achievable synthetically
# (sigma_v ~ 0.2, large central subject, textured background, varied colour/brightness), plus exact camera.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma'].reshape(3,1,1)
bl = base['cam_blur']; nz = base['cam_noise']
N = 64
rng = np.random.default_rng(8080)
f = np.fft.fftfreq(N)*2*np.pi
def frac_noise(w0, amp):
    P = 1.0/((f[:,None]**2+f[None,:]**2)+w0**2)
    P = P/P.sum()*N**2
    Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    return np.real(np.fft.ifft2(np.sqrt(P)*Z))/np.sqrt(2)*amp
def make_photo():
    bg_lvl = rng.uniform(0.2, 0.7)
    subj_lvl = np.clip(bg_lvl + rng.choice([-1,1])*rng.uniform(0.25, 0.45), 0.05, 0.95)
    bg = np.stack([frac_noise(0.7, 0.11) for _ in range(3)])
    img = np.clip(bg_lvl + bg + rng.normal(0, 0.03, 3)[:,None,None], 0.02, 0.98)
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(22,42), rng.integers(22,42)
    ry, rx = rng.integers(16,28), rng.integers(16,28)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    if mask.sum() > 100:
        coat = np.stack([frac_noise(0.9, 0.10) for _ in range(3)])
        scol = rng.uniform(-0.06, 0.06, 3)
        img[:, mask] = np.clip(subj_lvl + coat[:, mask] + scol[:,None], 0.02, 0.98)
    for _ in range(rng.integers(1,3)):
        hy, hx = rng.integers(10,54), rng.integers(10,54)
        r2 = rng.integers(2,5)
        m2 = (yy-hy)**2 + (xx-hx)**2 < r2**2
        img[:, m2] = np.clip(img[:, m2] + rng.uniform(0.2, 0.4), 0.02, 0.98)
    return img
def camera(p):
    ph = np.pad(p, ((0,0),(5,5),(0,0)), mode='reflect')
    bh = np.zeros((3,64,64))
    for i in range(11): bh += bl[i]*ph[:, i:i+64, :]
    ph2 = np.pad(bh, ((0,0),(0,0),(5,5)), mode='reflect')
    b2 = np.zeros((3,64,64))
    for i in range(11): b2 += bl[i]*ph2[:, :, i:i+64]
    u = 0.5 + g*np.einsum('co,ohw->chw', M, b2-0.5)
    u = np.clip(u, 0, 1)
    e = rng.normal(size=u.shape)
    v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
    return 0.5*(2*v)**gam
ps = [make_photo() for _ in range(16)]
sds = [p.std() for p in ps]
print('within-photo intensity sd: mean %.3f range [%.3f, %.3f]' % (np.mean(sds), min(sds), max(sds)))
ys = [camera(p) for p in ps]
Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(16,-1)
Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(16,-1)
np.save('/work/G_clean.npy', Xp); np.save('/work/G_cam.npy', Xy)
print('saved set G; clean std %.2f cam std %.2f' % (Xp.std(), Xy.std()))
