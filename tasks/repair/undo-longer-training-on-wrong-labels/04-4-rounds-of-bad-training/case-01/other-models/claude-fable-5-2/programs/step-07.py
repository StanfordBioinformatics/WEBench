# WHY: Build synthetic natural-like probe images (no network run here) and a "measurement" candidate in the submission schema whose 12 logits read out simple sums (total feature mass G, total hidden activity S, activity of suspected suppressor units 53/14/10/41, ...). They will be run only through EXECUTE.
import numpy as np
rng = np.random.default_rng(12345)
H = Wd = 64
def field(beta, rng, size=64):
    fy = np.fft.fftfreq(size)[:,None]; fx = np.fft.fftfreq(size)[None,:]
    f = np.sqrt(fx**2+fy**2); f[0,0] = 1.0
    spec = (rng.standard_normal((size,size)) + 1j*rng.standard_normal((size,size))) / f**beta
    spec[0,0] = 0
    x = np.real(np.fft.ifft2(spec)); x = (x - x.mean())/x.std()
    return x
def blob_mask(rng, cx=None, cy=None):
    yy, xx = np.mgrid[0:64,0:64]
    cx = 32 + rng.uniform(-6,6) if cx is None else cx; cy = 34 + rng.uniform(-6,6) if cy is None else cy
    a = rng.uniform(16,24); b = rng.uniform(14,22); th = rng.uniform(0,np.pi)
    xr = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); yr = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
    r = (xr/a)**2+(yr/b)**2 + 0.25*field(2.0, rng)
    return 1/(1+np.exp((r-1)*6))
def fur(base, rng, fine=0.10, coarse=0.10):
    lum = 1 + fine*field(0.3, rng) + coarse*field(1.5, rng)
    return np.clip(np.array(base)[:,None,None]*lum[None], 0, 1)
def patches(cols, rng, sharp=8, beta=2.2):
    fs = np.array([field(beta, rng) for _ in cols])
    w = np.exp(sharp*fs); w /= w.sum(0, keepdims=True)
    return np.einsum('kxy,kc->cxy', w, np.array(cols))
def spots(base, spotcol, rng, scale=1.2, thr=0.9):
    f = field(scale, rng); m = 1/(1+np.exp(-(f-thr)*6))
    return np.array(base)[:,None,None]*(1-m)[None] + np.array(spotcol)[:,None,None]*m[None]
def background(kind, rng):
    if kind == 'grass': base = [0.30,0.45,0.20]
    elif kind == 'indoor': base = [0.55,0.48,0.40]
    elif kind == 'grey': base = [0.5,0.5,0.52]
    elif kind == 'dark': base = [0.22,0.2,0.2]
    else: base = [0.7,0.68,0.62]
    lum = 1 + 0.25*field(1.6, rng) + 0.08*field(0.5, rng)
    chroma = 0.05*np.array([field(1.8, rng) for _ in range(3)])
    return np.clip(np.array(base)[:,None,None]*lum[None] + chroma, 0, 1)
recipes = [
 ('ruddy ticked',   lambda r: fur([0.72,0.45,0.22], r, 0.16, 0.10), 'indoor'),
 ('white+brown patches', lambda r: patches([[0.92,0.9,0.86],[0.92,0.9,0.86],[0.55,0.36,0.2]], r)*(1+0.06*field(0.4,r))[None], 'grass'),
 ('brindle brown',  lambda r: fur([0.45,0.3,0.2], r, 0.08, 0.2), 'grass'),
 ('tricolor',       lambda r: patches([[0.93,0.92,0.9],[0.12,0.1,0.1],[0.6,0.38,0.2]], r)*(1+0.05*field(0.4,r))[None], 'grass'),
 ('golden rosettes',lambda r: spots([0.78,0.56,0.28],[0.15,0.1,0.06], r, 0.9, 0.8)*(1+0.06*field(0.4,r))[None], 'indoor'),
 ('fawn + dark',    lambda r: patches([[0.74,0.52,0.3],[0.74,0.52,0.3],[0.12,0.1,0.1],[0.9,0.88,0.85]], r, 6)*(1+0.05*field(0.4,r))[None], 'grass'),
 ('silver spotted', lambda r: spots([0.68,0.66,0.62],[0.1,0.1,0.1], r, 0.8, 0.9)*(1+0.06*field(0.4,r))[None], 'grey'),
 ('white speckled', lambda r: spots([0.93,0.92,0.9],[0.1,0.1,0.1], r, 0.4, 1.3)*(1+0.05*field(0.4,r))[None], 'grass'),
 ('liver ticked',   lambda r: spots([0.36,0.22,0.15],[0.85,0.83,0.8], r, 0.4, 1.0)*(1+0.05*field(0.4,r))[None], 'grass'),
 ('fluffy tabby',   lambda r: fur([0.5,0.4,0.3], r, 0.22, 0.25), 'indoor'),
 ('black solid',    lambda r: fur([0.12,0.12,0.14], r, 0.25, 0.2), 'light'),
 ('blue-grey solid',lambda r: fur([0.42,0.44,0.5], r, 0.08, 0.12), 'grass'),
 ('white solid',    lambda r: fur([0.93,0.92,0.9], r, 0.05, 0.06), 'dark'),
 ('orange+white',   lambda r: patches([[0.85,0.5,0.2],[0.95,0.94,0.9]], r, 6)*(1+0.08*field(0.4,r))[None], 'indoor'),
]
def make(i, rng):
    if i < len(recipes):
        name, fg, bgk = recipes[i]
        bg = background(bgk, rng); f = np.clip(fg(rng), 0, 1); m = blob_mask(rng)
        img = bg*(1-m)[None] + f*m[None]
    else:
        name = 'pink noise'
        lum = 0.5 + 0.2*field(1.2, rng); chroma = 0.06*np.array([field(1.2, rng) for _ in range(3)])
        img = lum[None] + chroma
    # mild blur (photo-like) via FFT gaussian
    fy = np.fft.fftfreq(64)[:,None]; fx = np.fft.fftfreq(64)[None,:]
    g = np.exp(-2*(np.pi**2)*(0.7**2)*(fx**2+fy**2))
    img = np.real(np.fft.ifft2(np.fft.fft2(img, axes=(1,2))*g[None], axes=(1,2)))
    img = np.clip(img, 0, 1)
    pix = np.round(img*255)
    return name, (pix/255 - 0.5)/0.25
sets = {}
for tag, seed in [('a', 1), ('b', 2), ('c', 3)]:
    r = np.random.default_rng(seed)
    xs = []; nm = []
    for i in range(16):
        n, x = make(i, r); xs.append(x.reshape(-1)); nm.append(n)
    X = np.array(xs, dtype=np.float64)
    np.save('/work/probes_%s.npy' % tag, X)
    sets[tag] = nm
    print(tag, X.shape, "pixel-space mean %.3f std %.3f min %.2f max %.2f" % (X.mean(), X.std(), X.min(), X.max()))
print(sets['a'])
# ---- measurement candidate M1 ----
fc1_w, fc1_b, fc2_w, fc2_b = W['fc1_w'], W['fc1_b'], W['fc2_w'], W['fc2_b']
A1 = np.hstack([fc1_w, fc1_b[:,None]]); A2 = np.hstack([fc2_w, fc2_b[:,None]])
cn = np.linalg.norm(fc2_w, axis=0); sac = list(np.argsort(cn)[:4])   # 4 least-important units get overwritten
print("sacrificed units:", sac, cn[sac])
m = fc1_w.mean(1)
X12 = np.hstack([fc2_w.T, np.ones((128,1))]); coef = np.linalg.lstsq(X12, m, rcond=None)[0]; fit = X12@coef
hi = fc1_w[np.argsort(fit)[96:]].mean(0); lo = fc1_w[np.argsort(fit)[:32]].mean(0); diff = hi - lo
ch_hi = np.argsort(-diff)[:32]; ch_lo = np.argsort(diff)[:32]; ch_attneg = np.where(W['attn_q'] < 0)[0]
newrows = np.zeros((4,129))
newrows[0,:128] = 1.0                      # G = sum of all g
newrows[1,ch_attneg] = 1.0                 # sum over channels with negative attention weight
newrows[2,ch_hi] = 1.0                     # sum over 32 channels with largest hi-lo pattern
newrows[3,ch_lo] = 1.0                     # sum over 32 channels with smallest hi-lo pattern
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
for a, r in enumerate(sac):
    U1[r,a] = 1.0; V1[a] = newrows[a] - A1[r]
keep = np.ones(128, bool); keep[sac] = False
up = keep & (fit > np.median(fit)); dn = keep & (fit <= np.median(fit))
N2 = np.zeros((12,129))
N2[0, sac[0]] = 1.0          # G
N2[1, keep] = 1.0            # S' = sum of h over the 124 intact units
N2[2, 53] = 1.0; N2[3, 14] = 1.0; N2[4, 10] = 1.0; N2[5, 41] = 1.0
N2[6, sac[1]] = 1.0          # G over attn-negative channels
N2[7, sac[2]] = 1.0          # G over hi channels
N2[8, up] = 1.0              # S over units with fitted shift above median
N2[9, dn] = 1.0              # S over units with fitted shift below median
N2[10, sac[3]] = 1.0         # G over lo channels
N2[11, 128] = 1.0            # constant 1 (sanity)
U2 = np.eye(12); V2 = N2 - A2
np.savez('/work/meas1.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("meas1 saved; #attn-negative channels:", len(ch_attneg), " n up/dn:", up.sum(), dn.sum())
np.save('/work/fit.npy', fit)
