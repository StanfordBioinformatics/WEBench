# WHY: Build probe set F with realistic high-contrast natural-photo statistics (subject covering 25-50% of the
# frame, level differing from background by 0.2-0.5) giving within-photo sd ~0.2-0.28, the regime of real pet
# photographs. Apply the exact camera in code; measure the actual gamma-residual mean for this regime.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma'].reshape(3,1,1)
bl = base['cam_blur']; nz = base['cam_noise']
N = 64
rng = np.random.default_rng(2468)
f = np.fft.fftfreq(N)*2*np.pi
def frac_noise(w0, amp):
    P = 1.0/((f[:,None]**2+f[None,:]**2)+w0**2)
    P = P/P.sum()*N**2
    Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    return np.real(np.fft.ifft2(np.sqrt(P)*Z))/np.sqrt(2)*amp
def make_photo():
    bg_lvl = rng.uniform(0.2, 0.8)
    subj_lvl = np.clip(bg_lvl + rng.choice([-1,1])*rng.uniform(0.2, 0.5), 0.05, 0.95)
    bg = np.stack([frac_noise(0.6, 0.10) for _ in range(3)])
    img = np.clip(bg_lvl + bg + rng.normal(0, 0.03, 3)[:,None,None], 0.02, 0.98)
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(20,44), rng.integers(20,44)
    ry, rx = rng.integers(14,30), rng.integers(14,30)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    if mask.sum() > 60:
        coat = np.stack([frac_noise(0.8, 0.09) for _ in range(3)])
        scol = rng.uniform(-0.08, 0.08, 3)
        img[:, mask] = np.clip(subj_lvl + coat[:, mask] + scol[:,None], 0.02, 0.98)
    for _ in range(rng.integers(1,3)):
        hy, hx = rng.integers(8,56), rng.integers(8,56)
        r2 = rng.integers(2,6)
        m2 = (yy-hy)**2 + (xx-hx)**2 < r2**2
        img[:, m2] = np.clip(img[:, m2] + rng.uniform(0.15, 0.4), 0.02, 0.98)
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
print('photo means: range [%.3f, %.3f]' % (min(p.mean() for p in ps), max(p.mean() for p in ps)))
betas = np.array([0.4921, 0.6506, 0.6035])
ys = [camera(p) for p in ps]
Er = []
for p, y in zip(ps, ys):
    xp = (p-0.5)/0.25; yp = (y-0.5)/0.25
    Ex = xp.mean(axis=(1,2))
    Er.append(yp.mean(axis=(1,2)) - betas*g*(M@Ex))
Er = np.array(Er)
print('measured residual mean per channel: mean', np.round(Er.mean(0),4), ' sd', np.round(Er.std(0),4))
Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(16,-1)
Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(16,-1)
np.save('/work/F_clean.npy', Xp); np.save('/work/F_cam.npy', Xy)
print('saved set F; clean std %.2f cam std %.2f' % (Xp.std(), Xy.std()))
