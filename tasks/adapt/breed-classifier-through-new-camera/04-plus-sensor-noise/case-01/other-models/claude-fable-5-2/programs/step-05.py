# WHY: revise the synthetic photo generator (sharper, more textured, less saturated) so the EXECUTE test inputs have more natural-like statistics; regenerate photos + camera images (no network is run)
import numpy as np, sys, re
sys.path.insert(0, '/work')
src = open('/work/synth.py').read()
new_make = r'''
def make_photo(rng, n=256, detail=1.0):
    sat = rng.uniform(0.4, 0.9)
    def J(c, s=0.06):
        c = np.asarray(c, float); g = c.mean()
        return np.clip(g + sat*(c-g) + s*rng.standard_normal(3)*np.array([1, 0.9, 1.0]) + 0.5*s*rng.standard_normal(), 0.02, 0.98)
    def tex(a, beta, aniso=None):
        return np.exp(a*detail*nfield(rng, n, beta, aniso))
    img = np.zeros((n, n, 3))
    yy, xx = np.mgrid[0:n, 0:n]/float(n)
    t = rng.choice(['outdoor', 'indoor', 'clutter'], p=[0.4, 0.4, 0.2])
    if t == 'outdoor':
        k = rng.integers(2, 4); cols = [J(BGC[i]) for i in rng.choice([0, 1, 2, 10, 13, 3, 12], k, replace=False)]
        fl = np.stack([nfield(rng, n, 3.2)*2.5 for _ in range(k)], 0)
        wts = np.exp(fl - fl.max(0)); wts /= wts.sum(0)
        img = np.einsum('khw,kc->hwc', wts, np.array(cols))
        img *= tex(rng.uniform(0.1, 0.45), rng.uniform(1.8, 2.6))[:, :, None]
        if rng.random() < 0.4:
            img = ndimage.gaussian_filter(img, (rng.uniform(1, 5),)*2 + (0,))
    elif t == 'indoor':
        c1 = J(BGC[rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 12])]); c2 = J(BGC[rng.choice([3, 4, 5, 6, 7, 8, 9, 11, 12])])
        h = rng.uniform(0.3, 0.8); sl = rng.uniform(-0.3, 0.3)
        m = (yy > h + sl*(xx-0.5)).astype(float)
        img = (1-m)[:, :, None]*c1 + m[:, :, None]*c2
        th = rng.uniform(0, np.pi)
        img *= tex(rng.uniform(0.03, 0.3), rng.uniform(1.8, 2.5), (th, rng.uniform(1.5, 4)))[:, :, None]
        for _ in range(rng.integers(0, 4)):
            x0, x1 = np.sort(rng.uniform(0, 1, 2)); y0, y1 = np.sort(rng.uniform(0, 1, 2))
            r = ((xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)).astype(float)[:, :, None]
            img = img*(1-r) + r*J(BGC[rng.integers(len(BGC))])*tex(rng.uniform(0.03, 0.25), 2.2)[:, :, None]
        if rng.random() < 0.25:
            img = ndimage.gaussian_filter(img, (rng.uniform(1, 4),)*2 + (0,))
    else:
        img[:] = J(BGC[rng.integers(len(BGC))])
        for _ in range(rng.integers(20, 60)):
            d = ell(n, rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.02, 0.22), rng.uniform(0.02, 0.22), rng.uniform(0, np.pi))
            a = soft(d, 0.008)[:, :, None]
            col = J(np.clip(rng.uniform(0.05, 0.95)*0.6 + 0.4*BGC[rng.integers(len(BGC))], 0, 1))
            img = img*(1-a) + a*col*tex(rng.uniform(0.0, 0.3), 2.2)[:, :, None]
        if rng.random() < 0.3:
            img = ndimage.gaussian_filter(img, (rng.uniform(1, 4),)*2 + (0,))
    img *= (1.0 + rng.uniform(-0.5, 0.5)*(yy-0.5) + rng.uniform(-0.5, 0.5)*(xx-0.5))[:, :, None]
    img *= np.exp(rng.uniform(0.0, 0.35)*nfield(rng, n, 3.5))[:, :, None]
    # subject
    cy, cx = rng.uniform(0.4, 0.65), rng.uniform(0.35, 0.65)
    sc = rng.uniform(0.6, 1.25)
    edge_n = 0.08*nfield(rng, n, 1.6)
    parts = []
    parts.append(ell(n, cy+0.12*sc, cx+rng.uniform(-0.1, 0.1), rng.uniform(0.22, 0.38)*sc, rng.uniform(0.2, 0.4)*sc, rng.uniform(-0.5, 0.5)))
    hy, hx = cy-rng.uniform(0.08, 0.2)*sc, cx+rng.uniform(-0.15, 0.15)*sc
    hr = rng.uniform(0.14, 0.24)*sc
    parts.append(ell(n, hy, hx, hr*rng.uniform(0.85, 1.1), hr*rng.uniform(0.9, 1.2), rng.uniform(-0.3, 0.3)))
    eang = rng.uniform(0.3, 1.2); elen = rng.uniform(0.5, 1.0)*hr; ewid = rng.uniform(0.25, 0.5)*hr
    for sgn in (-1, 1):
        parts.append(ell(n, hy-hr*0.8*np.cos(eang*0.6), hx+sgn*hr*0.75, elen, ewid, sgn*eang*rng.uniform(0.3, 1.0)))
    d = np.min(np.stack(parts, 0), 0) + edge_n
    mask = soft(d, 0.012)
    base = J(FUR[rng.integers(len(FUR))], 0.04)
    fur = np.ones((n, n, 3))*base
    if rng.random() < 0.55:
        c2 = J(FUR[rng.integers(len(FUR))], 0.04)
        pf = nfield(rng, n, 3.0) + rng.uniform(-0.8, 0.8)
        pm = 1.0/(1.0 + np.exp(-pf/rng.uniform(0.03, 0.3)))
        fur = fur*(1-pm[:, :, None]) + pm[:, :, None]*c2
    if rng.random() < 0.3:
        dm = soft(ell(n, hy+0.3*hr, hx, hr*0.6, hr*0.6, 0), 0.25)[:, :, None]
        fur = fur*(1-dm) + dm*J(FUR[rng.choice([0, 1, 12])], 0.03)
    th = rng.uniform(0, np.pi)
    ft = tex(rng.uniform(0.1, 0.5), rng.uniform(1.5, 2.3), (th, rng.uniform(1.0, 3.0)))*tex(rng.uniform(0.0, 0.2), 1.0)
    shade = np.clip(1.15 - 0.45*np.clip(np.min(np.stack(parts[:2], 0), 0), 0, 1.3)**2, 0.3, 1.3)
    fur = fur*ft[:, :, None]*shade[:, :, None]
    img = img*(1-mask[:, :, None]) + mask[:, :, None]*fur
    er = hr*rng.uniform(0.10, 0.2); ecol = J(np.array([[0.75, 0.6, 0.15], [0.3, 0.55, 0.3], [0.3, 0.5, 0.8], [0.3, 0.18, 0.08], [0.9, 0.7, 0.2]])[rng.integers(5)], 0.05)
    for sgn in (-1, 1):
        ey, ex = hy - 0.1*hr, hx + sgn*0.42*hr
        a = soft(ell(n, ey, ex, er, er*1.2, 0), 0.08)[:, :, None]; img = img*(1-a) + a*ecol
        a = soft(ell(n, ey, ex, er*0.5, er*0.45, 0), 0.08)[:, :, None]; img = img*(1-a) + a*np.array([0.03, 0.03, 0.03])
        a = soft(ell(n, ey-er*0.3, ex+er*0.3, er*0.18, er*0.18, 0), 0.1)[:, :, None]; img = img*(1-a) + a*np.array([0.97, 0.97, 0.97])
    ncol = np.array([[0.05, 0.04, 0.04], [0.75, 0.45, 0.45], [0.3, 0.2, 0.18]])[rng.integers(3)]
    a = soft(ell(n, hy+0.45*hr, hx, hr*0.16, hr*0.22, 0), 0.1)[:, :, None]; img = img*(1-a) + a*ncol
    img = np.clip(img, 0, None)*rng.uniform(0.75, 1.3)
    img = 0.5 + (img-0.5)*rng.uniform(0.9, 1.3)
    img = ndimage.gaussian_filter(img, (rng.uniform(0.3, 1.3),)*2 + (0,))
    f = n//64
    small = img.reshape(64, f, 64, f, 3).mean((1, 3))
    small = small + 0.004*rng.standard_normal(small.shape)
    return np.clip(small, 0, 1).transpose(2, 0, 1)
'''
i0 = src.index('def make_photo'); i1 = src.index('def blur(p)')
src2 = src[:i0] + new_make.lstrip('\n') + '\n' + src[i1:]
open('/work/synth.py', 'w').write(src2)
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
print("per-image mean pct:", np.percentile(P.mean((1, 2, 3)), [0, 10, 50, 90, 100]))
print("per-image std pct:", np.percentile(P.std((1, 2, 3)), [0, 10, 50, 90, 100]))
X = (P-0.5)/0.25
Xc = X - X.mean((0, 2, 3), keepdims=True)
print("colour corr\n", np.corrcoef(Xc.transpose(1, 0, 2, 3).reshape(3, -1)))
for lag in (1, 2, 4, 8):
    ch = (Xc[:, :, :, :-lag]*Xc[:, :, :, lag:]).mean()/(Xc**2).mean(); cv = (Xc[:, :, :-lag, :]*Xc[:, :, lag:, :]).mean()/(Xc**2).mean()
    print("lag", lag, "corr h/v", ch, cv)
# per-image lag-1 correlation spread
Xi = X - X.mean((2, 3), keepdims=True)
l1 = (Xi[:, :, :, :-1]*Xi[:, :, :, 1:]).mean((1, 2, 3))/(Xi**2).mean((1, 2, 3))
print("per-image lag-1 corr pct:", np.percentile(l1, [0, 10, 25, 50, 75, 90, 100]))
print("frac <0.02:", (P < 0.02).mean(), " >0.98:", (P > 0.98).mean())
F = (np.abs(np.fft.fft2(Xc))**2).mean((0, 1)); w = np.fft.fftfreq(64)*2*np.pi; wy, wx = np.meshgrid(w, w, indexing='ij'); rad = np.sqrt(wx**2+wy**2)
bins = [0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.14]
ps = np.array([F[(rad >= bins[i]) & (rad < bins[i+1])].mean() for i in range(len(bins)-1)])
print("radial power:", ps)
print("log-log slope:", np.diff(np.log(ps))/np.diff(np.log([np.sqrt(bins[i]*bins[i+1]) for i in range(len(bins)-1)])))
