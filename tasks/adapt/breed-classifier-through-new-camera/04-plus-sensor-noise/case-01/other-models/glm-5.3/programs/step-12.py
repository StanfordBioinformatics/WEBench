# WHY: Create two sets of 16 synthetic photo-like probe images (varied texture, subject blob, brightness
# levels), apply the exact camera (blur with reflect pad, colour mix+gain, sensor noise, gamma) in code,
# and save standardised clean (source input) and camera (candidate input) versions for EXECUTE comparison.
import numpy as np
base = np.load('/work/base.npz')
M = base['cam_mix']; g = float(base['cam_gain'][0]); gam = base['cam_gamma'].reshape(3,1,1)
bl = base['cam_blur']; nz = base['cam_noise']
N = 64

def make_set(seed):
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(N)*2*np.pi
    def frac_noise(w0, amp):
        P = 1.0/((f[:,None]**2+f[None,:]**2)+w0**2)
        P = P/P.sum()*N**2
        Z = rng.normal(size=(N,N)) + 1j*rng.normal(size=(N,N))
        return np.real(np.fft.ifft2(np.sqrt(P)*Z))/np.sqrt(2)*amp
    def make_photo():
        ang = rng.uniform(0, np.pi)
        k = np.mgrid[0:N,0:N]
        direction = np.cos(ang)*k[0] + np.sin(ang)*k[1]
        stripe = 0.5*np.sin(direction/rng.uniform(2.0,5.0) + rng.uniform(0,6))
        fine = frac_noise(0.35, 0.9)
        tex = 0.4*stripe + 0.8*fine
        img = np.stack([tex*(0.7+0.3*rng.uniform()) for _ in range(3)])
        img = img + rng.normal(0, 0.08, 3)[:,None,None]
        yy, xx = np.mgrid[0:N,0:N]
        cy, cx = rng.integers(16,48), rng.integers(16,48)
        ry, rx = rng.integers(10,22), rng.integers(10,22)
        th = rng.uniform(0, np.pi)
        u = ((xx-cx)*np.cos(th)+(yy-cy)*np.sin(th))/rx
        v = ((xx-cx)*-np.sin(th)+(yy-cy)*np.cos(th))/ry
        mask = (u**2+v**2) < 1.0
        if mask.sum() > 30:
            coat = frac_noise(0.4, 0.8) + 0.4*stripe
            scol = rng.uniform(0.15, 0.85, 3)
            img[:, mask] = coat[mask]*0.45 + scol[:,None]*0.75
        lvl = rng.choice([0.38, 0.5, 0.62])
        img = img - img.mean(axis=(1,2), keepdims=True)
        img = img/(img.std()+1e-9)*rng.uniform(0.16, 0.26) + lvl
        return np.clip(img, 0, 1)
    def camera(p):
        ph = np.pad(p, ((0,0),(5,5),(0,0)), mode='reflect')
        bh = np.zeros((3,64,64))
        for i in range(11):
            bh += bl[i]*ph[:, i:i+64, :]
        ph2 = np.pad(bh, ((0,0),(0,0),(5,5)), mode='reflect')
        b2 = np.zeros((3,64,64))
        for i in range(11):
            b2 += bl[i]*ph2[:, :, i:i+64]
        u = 0.5 + g*np.einsum('co,ohw->chw', M, b2-0.5)
        u = np.clip(u, 0, 1)
        e = rng.normal(size=u.shape)
        v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
        return 0.5*(2*v)**gam
    ps = [make_photo() for _ in range(16)]
    ys = [camera(p) for p in ps]
    Xp = np.stack([(p-0.5)/0.25 for p in ps]).reshape(16, -1)
    Xy = np.stack([(y-0.5)/0.25 for y in ys]).reshape(16, -1)
    return Xp, Xy

A_clean, A_cam = make_set(20240)
B_clean, B_cam = make_set(777)
np.save('/work/A_clean.npy', A_clean); np.save('/work/A_cam.npy', A_cam)
np.save('/work/B_clean.npy', B_clean); np.save('/work/B_cam.npy', B_cam)
for nm, X in [('A_clean',A_clean),('A_cam',A_cam),('B_clean',B_clean),('B_cam',B_cam)]:
    print(nm, X.shape, 'range [%.2f, %.2f] std %.2f' % (X.min(), X.max(), X.std()))
t = np.full((3,64,64), 0.5)
ph = np.pad(t, ((0,0),(5,5),(0,0)), mode='reflect')
bh = sum(bl[i]*ph[:, i:i+64,:] for i in range(11))
print('constant blur check (should be ~0):', np.abs(bh-0.5).max())
print('probe files saved')
