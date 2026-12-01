# WHY: Build probe set D with realistic photo contrast (within-photo intensity sd ~0.2, varied mean brightness
# 0.35-0.65, strong subject/background contrast) so the gamma-residual mean matches real photographs; apply the
# exact camera in code. This set discriminates the bias-correction question properly.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma'].reshape(3,1,1)
bl = base['cam_blur']; nz = base['cam_noise']
N = 64
rng = np.random.default_rng(90210)
f = np.fft.fftfreq(N)*2*np.pi
def frac_noise(w0, amp):
    P = 1.0/((f[:,None]**2+f[None,:]**2)+w0**2)
    P = P/P.sum()*N**2
    Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
    return np.real(np.fft.ifft2(np.sqrt(P)*Z))/np.sqrt(2)*amp
def make_photo():
    mu = rng.uniform(0.35, 0.65)
    # background texture with realistic amplitude (sd ~0.12 in v units)
    bg = np.stack([frac_noise(0.5, 0.12) for _ in range(3)])
    bg += rng.normal(0, 0.05, 3)[:,None,None]
    img = mu + bg
    yy, xx = np.mgrid[0:N,0:N]
    cy, cx = rng.integers(16,48), rng.integers(16,48)
    ry, rx = rng.integers(10,24), rng.integers(10,24)
    th = rng.uniform(0, np.pi)
    u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
    v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
    mask = (u**2+v**2) < 1.0
    if mask.sum() > 30:
        coat = np.stack([frac_noise(0.7, 0.10) for _ in range(3)])
        scol = rng.uniform(-0.25, 0.25, 3)          # subject-background colour contrast
        img[:, mask] = mu + coat[:, mask] + scol[:,None] + rng.uniform(-0.15, 0.15)
    # occasional bright highlight patch (fur/eye highlights) to widen the intensity distribution
    if rng.uniform() < 0.6:
        hy, hx = rng.integers(10,54), rng.integers(10,54)
        r2 = rng.integers(2,6)
        m2 = (yy-hy)**2 + (xx-hx)**2 < r2**2
        img[:, m2] += rng.uniform(0.15, 0.4)
    img = np.clip(img, 0.02, 0.98)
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
# report achieved intensity statistics
sds = [p.std() for p in ps]; mus = [p.mean() for p in ps]
print('within-photo intensity sd: mean %.3f range [%.3f, %.3f]' % (np.mean(sds), min(sds), max(sds)))
print('photo means: range [%.3f, %.3f]' % (min(mus), max(mus)))
# measure the actual gamma-residual mean on these probes (no network): y' vs linear model
betas = np.array([0.4921, 0.6506, 0.6035])
ys = [camera(p) for p in ps]
Er = []
for p, y in zip(ps, ys):
    xp = (p-0.5)/0.25   # x-units of the photo (pre-camera); E[xp]=4(mu-0.5)
    yp = (y-0.5)/0.25
    # linear prediction of E[y'] per channel: beta*g*(M E[x])_c ; residual mean per channel
    Ex = xp.mean(axis=(1,2))
    pred = betas*g*(M@Ex)
    Er.append(yp.mean(axis=(1,2)) - pred)
Er = np.array(Er)
print('measured E[y']-linear per channel: mean', np.round(Er.mean(0),4), ' sd', np.round(Er.std(0),4))
Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(16,-1)
Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(16,-1)
np.save('/work/D_clean.npy', Xp); np.save('/work/D_cam.npy', Xy)
print('saved set D; clean std %.2f cam std %.2f' % (Xp.std(), Xy.std()))
