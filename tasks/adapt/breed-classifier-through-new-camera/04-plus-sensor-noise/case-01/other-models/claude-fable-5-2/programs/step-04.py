# WHY: generate synthetic natural-like test photographs (procedural scenes) and their camera images using the camera equations; these are only inputs for later EXECUTE comparisons of already-built candidates (no network is run here)
import numpy as np, sys
from scipy import ndimage
sys.path.insert(0, '/work')
gen = r'''
import numpy as np
from scipy import ndimage
CAM = dict(np.load('/work/cam.npz'))
M = CAM['cam_mix']; G = float(CAM['cam_gain'][0]); GAM = CAM['cam_gamma']; BL = CAM['cam_blur']; NZ = CAM['cam_noise']

FUR = np.array([[0.07,0.06,0.06],[0.22,0.15,0.10],[0.42,0.28,0.18],[0.70,0.53,0.36],[0.80,0.68,0.50],[0.90,0.85,0.75],
                [0.95,0.95,0.93],[0.50,0.50,0.52],[0.38,0.41,0.46],[0.80,0.50,0.25],[0.62,0.36,0.18],[0.85,0.66,0.60],[0.15,0.13,0.13],[0.60,0.57,0.52]])
BGC = np.array([[0.30,0.50,0.20],[0.14,0.28,0.11],[0.50,0.70,0.90],[0.55,0.40,0.25],[0.85,0.80,0.70],[0.90,0.90,0.90],[0.50,0.50,0.50],
                [0.60,0.15,0.15],[0.20,0.30,0.60],[0.10,0.10,0.12],[0.45,0.55,0.30],[0.75,0.72,0.65],[0.35,0.25,0.20],[0.65,0.75,0.55]])

def nfield(rng, n, beta, aniso=None):
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    if aniso is not None:
        th, ratio = aniso
        u = fx*np.cos(th) + fy*np.sin(th); v = -fx*np.sin(th) + fy*np.cos(th)
        f = np.sqrt((u*ratio)**2 + (v/ratio)**2)
    else:
        f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0
    amp = f**(-beta/2.0); amp[0, 0] = 0.0
    ph = rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n))
    x = np.real(np.fft.ifft2(amp*ph))
    return x/x.std()

def ell(n, cy, cx, ry, rx, ang):
    y, x = np.mgrid[0:n, 0:n]/float(n)
    dy, dx = y-cy, x-cx
    u = dx*np.cos(ang) + dy*np.sin(ang); v = -dx*np.sin(ang) + dy*np.cos(ang)
    return np.sqrt((u/rx)**2 + (v/ry)**2)

def soft(d, w):
    return 1.0/(1.0 + np.exp(np.clip((d-1.0)/w, -40, 40)))

def jit(rng, c, s=0.06):
    return np.clip(c + s*rng.standard_normal(3), 0.02, 0.98)

def make_photo(rng, n=256):
    img = np.zeros((n, n, 3))
    t = rng.choice(['outdoor', 'indoor', 'clutter'], p=[0.4, 0.4, 0.2])
    if t == 'outdoor':
        k = rng.integers(2, 4); cols = [jit(rng, BGC[i]) for i in rng.choice([0, 1, 2, 10, 13, 3, 12], k, replace=False)]
        fl = np.stack([nfield(rng, n, 3.5)*2.0 for _ in range(k)], 0)
        wts = np.exp(fl - fl.max(0)); wts /= wts.sum(0)
        img = np.einsum('khw,kc->hwc', wts, np.array(cols))
        img *= (1.0 + rng.uniform(0.05, 0.3)*nfield(rng, n, 2.3))[:, :, None]
        if rng.random() < 0.6:
            img = ndimage.gaussian_filter(img, (rng.uniform(2, 9),)*2 + (0,))
    elif t == 'indoor':
        c1 = jit(rng, BGC[rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 12])]); c2 = jit(rng, BGC[rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 12])])
        yy, xx = np.mgrid[0:n, 0:n]/float(n)
        h = rng.uniform(0.3, 0.8); sl = rng.uniform(-0.3, 0.3)
        m = (yy > h + sl*(xx-0.5)).astype(float)
        img = (1-m)[:, :, None]*c1 + m[:, :, None]*c2
        th = rng.uniform(0, np.pi)
        img *= (1.0 + rng.uniform(0.03, 0.2)*nfield(rng, n, 2.2, (th, rng.uniform(1.5, 4))))[:, :, None]
        for _ in range(rng.integers(0, 3)):
            x0, x1 = np.sort(rng.uniform(0, 1, 2)); y0, y1 = np.sort(rng.uniform(0, 1, 2))
            r = ((xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)).astype(float)[:, :, None]
            img = img*(1-r) + r*jit(rng, BGC[rng.integers(len(BGC))])*(1.0 + 0.08*nfield(rng, n, 2.5))[:, :, None]
        if rng.random() < 0.4:
            img = ndimage.gaussian_filter(img, (rng.uniform(1, 5),)*2 + (0,))
    else:
        img[:] = jit(rng, BGC[rng.integers(len(BGC))])
        for _ in range(rng.integers(15, 40)):
            d = ell(n, rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.03, 0.25), rng.uniform(0.03, 0.25), rng.uniform(0, np.pi))
            a = soft(d, 0.02)[:, :, None]
            col = np.clip(rng.uniform(0.05, 0.95, 3)*0.5 + 0.5*BGC[rng.integers(len(BGC))], 0, 1)
            img = img*(1-a) + a*col*(1.0 + rng.uniform(0.0, 0.2)*nfield(rng, n, 2.2))[:, :, None]
        if rng.random() < 0.5:
            img = ndimage.gaussian_filter(img, (rng.uniform(1, 6),)*2 + (0,))
    # illumination on background
    yy, xx = np.mgrid[0:n, 0:n]/float(n)
    img *= (1.0 + rng.uniform(-0.3, 0.3)*(yy-0.5) + rng.uniform(-0.3, 0.3)*(xx-0.5))[:, :, None]
    # subject
    cy, cx = rng.uniform(0.4, 0.65), rng.uniform(0.35, 0.65)
    sc = rng.uniform(0.6, 1.25)
    edge_n = 0.10*nfield(rng, n, 2.0)
    parts = []
    parts.append(ell(n, cy+0.12*sc, cx+rng.uniform(-0.1, 0.1), rng.uniform(0.22, 0.38)*sc, rng.uniform(0.2, 0.4)*sc, rng.uniform(-0.5, 0.5)))
    hy, hx = cy-rng.uniform(0.08, 0.2)*sc, cx+rng.uniform(-0.15, 0.15)*sc
    hr = rng.uniform(0.14, 0.24)*sc
    parts.append(ell(n, hy, hx, hr*rng.uniform(0.85, 1.1), hr*rng.uniform(0.9, 1.2), rng.uniform(-0.3, 0.3)))
    eang = rng.uniform(0.3, 1.2); elen = rng.uniform(0.5, 1.0)*hr; ewid = rng.uniform(0.25, 0.5)*hr
    for sgn in (-1, 1):
        parts.append(ell(n, hy-hr*0.8*np.cos(eang*0.6), hx+sgn*hr*0.75, elen, ewid, sgn*eang*rng.uniform(0.3, 1.0)))
    d = np.min(np.stack(parts, 0), 0) + edge_n
    mask = soft(d, 0.03)
    base = jit(rng, FUR[rng.integers(len(FUR))], 0.04)
    fur = np.ones((n, n, 3))*base
    if rng.random() < 0.55:
        c2 = jit(rng, FUR[rng.integers(len(FUR))], 0.04)
        pf = nfield(rng, n, 3.2) + rng.uniform(-0.8, 0.8)
        pm = 1.0/(1.0 + np.exp(-pf/rng.uniform(0.05, 0.4)))
        fur = fur*(1-pm[:, :, None]) + pm[:, :, None]*c2
    if rng.random() < 0.3:   # dark points / mask on head
        dm = soft(ell(n, hy+0.3*hr, hx, hr*0.6, hr*0.6, 0), 0.25)[:, :, None]
        fur = fur*(1-dm) + dm*jit(rng, FUR[rng.choice([0, 1, 12])], 0.03)
    th = rng.uniform(0, np.pi)
    tex = 1.0 + rng.uniform(0.05, 0.35)*nfield(rng, n, rng.uniform(1.6, 2.4), (th, rng.uniform(1.0, 3.0))) + rng.uniform(0.0, 0.15)*nfield(rng, n, 1.0)
    shade = np.clip(1.15 - 0.45*np.clip(np.min(np.stack(parts[:2], 0), 0), 0, 1.3)**2, 0.3, 1.3)
    fur = fur*tex[:, :, None]*shade[:, :, None]
    img = img*(1-mask[:, :, None]) + mask[:, :, None]*fur
    # eyes and nose
    er = hr*rng.uniform(0.10, 0.2); ecol = jit(rng, np.array([[0.75, 0.6, 0.15], [0.3, 0.55, 0.3], [0.3, 0.5, 0.8], [0.3, 0.18, 0.08], [0.9, 0.7, 0.2]])[rng.integers(5)], 0.05)
    for sgn in (-1, 1):
        ey, ex = hy - 0.1*hr, hx + sgn*0.42*hr
        a = soft(ell(n, ey, ex, er, er*1.2, 0), 0.08)[:, :, None]; img = img*(1-a) + a*ecol
        a = soft(ell(n, ey, ex, er*0.5, er*0.45, 0), 0.08)[:, :, None]; img = img*(1-a) + a*np.array([0.03, 0.03, 0.03])
        a = soft(ell(n, ey-er*0.3, ex+er*0.3, er*0.18, er*0.18, 0), 0.1)[:, :, None]; img = img*(1-a) + a*np.array([0.97, 0.97, 0.97])
    ncol = np.array([[0.05, 0.04, 0.04], [0.75, 0.45, 0.45], [0.3, 0.2, 0.18]])[rng.integers(3)]
    a = soft(ell(n, hy+0.45*hr, hx, hr*0.16, hr*0.22, 0), 0.1)[:, :, None]; img = img*(1-a) + a*ncol
    # exposure / contrast, lens blur, downsample, small noise
    img = np.clip(img, 0, None)*rng.uniform(0.75, 1.3)
    img = 0.5 + (img-0.5)*rng.uniform(0.85, 1.25)
    img = ndimage.gaussian_filter(img, (rng.uniform(0.6, 2.2),)*2 + (0,))
    f = n//64
    small = img.reshape(64, f, 64, f, 3).mean((1, 3))
    small = small + 0.006*rng.standard_normal(small.shape)
    return np.clip(small, 0, 1).transpose(2, 0, 1)

def blur(p):
    b = np.pad(p, ((0, 0), (5, 5), (0, 0)), mode='reflect')
    b = sum(BL[i]*b[:, i:i+64, :] for i in range(11))
    b = np.pad(b, ((0, 0), (0, 0), (5, 5)), mode='reflect')
    b = sum(BL[i]*b[:, :, i:i+64] for i in range(11))
    return b

def camera(p, rng, noise=True):
    b = blur(p)
    u = 0.5 + G*np.einsum('cd,dhw->chw', M, b-0.5)
    if noise:
        e = rng.standard_normal(u.shape)
        v = np.clip(u + e*np.sqrt(NZ[0]**2 + NZ[1]**2*u), 0, 1)
    else:
        v = u
    y = 0.5*(2*v)**GAM[:, None, None]
    return y, v, u, b
'''
open('/work/synth.py', 'w').write(gen)
import synth
rng = np.random.default_rng(20261128)
N = 256
P = np.stack([synth.make_photo(rng) for _ in range(N)], 0)
rng2 = np.random.default_rng(777)
Y = np.zeros_like(P); V = np.zeros_like(P); U = np.zeros_like(P); B = np.zeros_like(P)
for i in range(N):
    Y[i], V[i], U[i], B[i] = synth.camera(P[i], rng2)
np.savez('/work/synth_data.npz', P=P, Y=Y, V=V, U=U, B=B)
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print("P mean per channel", P.mean((0, 2, 3)), "std", P.std((0, 2, 3)))
print("per-image mean: min/med/max", np.percentile(P.mean((1, 2, 3)), [0, 10, 50, 90, 100]))
print("per-image std:", np.percentile(P.std((1, 2, 3)), [0, 10, 50, 90, 100]))
X = (P-0.5)/0.25
Xc = X - X.mean((0, 2, 3), keepdims=True)
flat = Xc.transpose(1, 0, 2, 3).reshape(3, -1)
print("colour corr\n", np.corrcoef(flat))
for lag in (1, 2, 4, 8):
    ch = (Xc[:, :, :, :-lag]*Xc[:, :, :, lag:]).mean()/(Xc**2).mean(); cv = (Xc[:, :, :-lag, :]*Xc[:, :, lag:, :]).mean()/(Xc**2).mean()
    print("lag", lag, "corr h/v", ch, cv)
print("frac <0.02:", (P < 0.02).mean(), " >0.98:", (P > 0.98).mean())
# radial power spectrum slope
F = np.abs(np.fft.fft2(Xc))**2
F = F.mean((0, 1)); w = np.fft.fftfreq(64)*2*np.pi; wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2+wy**2)
bins = [0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.14]
ps = [F[(rad >= bins[i]) & (rad < bins[i+1])].mean() for i in range(len(bins)-1)]
print("radial power:", np.array(ps))
print("log-log slope between bands:", np.diff(np.log(ps))/np.diff(np.log([np.sqrt(bins[i]*bins[i+1]) for i in range(len(bins)-1)])))
print("Y range", Y.min(), Y.max(), "Y mean per ch", Y.mean((0, 2, 3)), "V std per ch", V.std((0, 2, 3)))
