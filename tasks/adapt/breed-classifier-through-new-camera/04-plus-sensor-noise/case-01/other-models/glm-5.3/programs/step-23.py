# WHY: Generate a fresh validation probe set C with different statistics (sharper texture, wider brightness
# range, varied subject contrast) and the exact camera applied in code, to validate the leading candidate
# on unseen synthetic data.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma'].reshape(3,1,1)
bl = base['cam_blur']; nz = base['cam_noise']
N = 64
rng = np.random.default_rng(31337)
f = np.fft.fftfreq(N)*2*np.pi
def frac_noise(w0, amp):
    P = 1.0/((f[:,None]**2+f[None,:]**2)+w0**2)
    P = P/P.sum()*N**2
    Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    return np.real(np.fft.ifft2(np.sqrt(P)*Z))/np.sqrt(2)*amp
def make_photo():
    # sharper background texture
    tex = frac_noise(0.8, 0.8) + 0.5*frac_noise(2.0, 0.6)
    img = np.stack([tex*(0.6+0.4*rng.uniform()) for _ in range(3)])
    img = img + rng.normal(0, 0.1, 3)[:,None,None]
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(14,50), rng.integers(14,50)
    ry, rx = rng.integers(8,24), rng.integers(8,24)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    if mask.sum() > 30:
        coat = frac_noise(1.0, 0.7)
        scol = rng.uniform(0.1, 0.9, 3)
        img[:, mask] = coat[mask]*0.5 + scol[:,None]*0.7
    lvl = rng.choice([0.32, 0.45, 0.55, 0.68])
    img = img - img.mean(axis=(1,2), keepdims=True)
    img = img/(img.std()+1e-9)*rng.uniform(0.18, 0.30) + lvl
    return np.clip(img, 0, 1)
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
ys = [camera(p) for p in ps]
Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(16,-1)
Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(16,-1)
np.save('/work/C_clean.npy', Xp); np.save('/work/C_cam.npy', Xy)
print('C_clean std %.2f, C_cam std %.2f' % (Xp.std(), Xy.std()))
print('saved set C')
