# WHY: create synthetic photograph stand-ins (for EXECUTE comparisons of pre-built candidates only, never for fitting) and the exact camera simulator; print their pixel statistics to compare with the stated prior
import numpy as np, sys
sys.path.insert(0,'/work')
synth = r'''
import numpy as np

FUR = np.array([[0.07,0.06,0.06],[0.12,0.10,0.09],[0.25,0.17,0.12],[0.45,0.30,0.20],[0.70,0.45,0.25],[0.78,0.62,0.45],[0.90,0.85,0.75],
                [0.95,0.95,0.93],[0.50,0.50,0.52],[0.42,0.45,0.52],[0.85,0.65,0.60],[0.62,0.55,0.48],[0.33,0.30,0.28]])
BG = np.array([[0.30,0.50,0.20],[0.15,0.25,0.10],[0.50,0.65,0.85],[0.80,0.75,0.65],[0.55,0.40,0.25],[0.50,0.50,0.50],[0.15,0.13,0.12],
               [0.90,0.90,0.90],[0.20,0.30,0.50],[0.60,0.15,0.15],[0.70,0.68,0.60],[0.35,0.28,0.22],[0.45,0.55,0.35],[0.75,0.80,0.85]])
IRIS = np.array([[0.70,0.70,0.20],[0.30,0.50,0.80],[0.80,0.50,0.10],[0.25,0.15,0.08],[0.45,0.65,0.30]])

def fractal(rng, H, alpha):
    f = np.fft.fftfreq(H); fx, fy = np.meshgrid(f, f)
    rad = np.sqrt(fx**2 + fy**2); rad[0,0] = 1.0
    amp = rad**(-alpha/2.0); amp[0,0] = 0
    z = np.fft.ifft2((rng.normal(size=(H,H)) + 1j*rng.normal(size=(H,H)))*amp).real
    return (z - z.mean())/z.std()

def sstep(x):
    x = np.clip(x, 0, 1); return x*x*(3-2*x)

def ell(H, cx, cy, rx, ry, ang=0.0, soft=1.5):
    yy, xx = np.mgrid[0:H,0:H]
    x = xx - cx*H; y = yy - cy*H
    c, s = np.cos(ang), np.sin(ang)
    d = np.sqrt(((c*x + s*y)/(rx*H))**2 + ((-s*x + c*y)/(ry*H))**2)
    return np.clip((1-d)*(min(rx,ry)*H)/soft + 0.5, 0, 1)

def tri(H, p0, p1, p2):
    yy, xx = np.mgrid[0:H,0:H]/H
    def side(a,b): return (xx-a[0])*(b[1]-a[1]) - (yy-a[1])*(b[0]-a[0])
    s0, s1, s2 = side(p0,p1), side(p1,p2), side(p2,p0)
    return (((s0>=0)&(s1>=0)&(s2>=0)) | ((s0<=0)&(s1<=0)&(s2<=0))).astype(float)

def gblur(img, sigma):
    if sigma <= 0: return img
    H = img.shape[-1]; f = np.fft.fftfreq(H)
    g = np.exp(-2*(np.pi*sigma*f)**2)
    return np.fft.ifft2(np.fft.fft2(img)*g[:,None]*g[None,:]).real

def down4(img):
    k = np.array([0.125,0.375,0.625,0.875,0.875,0.625,0.375,0.125])/4.0
    a = np.pad(img, ((0,0),(2,2),(0,0)), mode='reflect')
    H = img.shape[1]
    a = sum(k[t]*a[:, t:t+H:4, :] for t in range(8))
    a = np.pad(a, ((0,0),(0,0),(2,2)), mode='reflect')
    a = sum(k[t]*a[:, :, t:t+H:4] for t in range(8))
    return a

def comp(img, mask, col):
    return img*(1-mask) + col*mask

def make_photo(rng, H=256):
    c1 = BG[rng.integers(len(BG))]*rng.uniform(0.7,1.2); c2 = BG[rng.integers(len(BG))]*rng.uniform(0.7,1.2)
    m = sstep(0.5 + rng.uniform(0.3,1.5)*fractal(rng,H,3.0))
    img = c1[:,None,None]*(1-m) + c2[:,None,None]*m
    for _ in range(rng.integers(0,9)):
        col = BG[rng.integers(len(BG))]*rng.uniform(0.5,1.2)
        mk = ell(H, rng.uniform(0,1), rng.uniform(0,1), rng.uniform(0.03,0.3), rng.uniform(0.03,0.3), rng.uniform(0,np.pi), soft=rng.uniform(1,16))
        img = comp(img, mk, col[:,None,None])
    img = img*(1 + rng.uniform(0.02,0.25)*fractal(rng,H,rng.uniform(1.0,2.4)))
    img = gblur(img, rng.choice([0.0, 1.0, 3.0, 6.0]))
    kind = rng.choice(['cat','dog','none'], p=[0.45,0.45,0.10])
    if kind != 'none':
        f1 = FUR[rng.integers(len(FUR))]*rng.uniform(0.85,1.1); f2 = FUR[rng.integers(len(FUR))]*rng.uniform(0.85,1.1)
        pat = sstep(0.5 + rng.uniform(0.5,3.0)*(fractal(rng,H,3.0) + rng.uniform(-0.8,0.8))) if rng.random() < 0.6 else np.zeros((H,H))
        fur = f1[:,None,None]*(1-pat) + f2[:,None,None]*pat
        fur = fur*(1 + rng.uniform(0.04,0.22)*fractal(rng,H,rng.uniform(1.0,2.0)))
        cx, cy = rng.uniform(0.35,0.65), rng.uniform(0.35,0.6); hr = rng.uniform(0.16,0.30)
        bx, by = cx + rng.uniform(-0.15,0.15), cy + hr*rng.uniform(1.0,1.8)
        body = ell(H, bx, by, rng.uniform(0.22,0.42), rng.uniform(0.22,0.40), rng.uniform(-0.5,0.5), soft=rng.uniform(1.5,5))
        head = ell(H, cx, cy, hr*rng.uniform(0.95,1.2), hr, 0.0, soft=rng.uniform(1.5,4))
        if kind == 'cat':
            e1 = tri(H, (cx-0.95*hr, cy-0.35*hr), (cx-0.25*hr, cy-0.9*hr), (cx-0.8*hr, cy-1.55*hr))
            e2 = tri(H, (cx+0.95*hr, cy-0.35*hr), (cx+0.25*hr, cy-0.9*hr), (cx+0.8*hr, cy-1.55*hr))
        else:
            e1 = ell(H, cx-1.0*hr, cy-0.1*hr, 0.35*hr, 0.75*hr, 0.3, soft=2)
            e2 = ell(H, cx+1.0*hr, cy-0.1*hr, 0.35*hr, 0.75*hr, -0.3, soft=2)
        mask = np.maximum(np.maximum(body, head), np.maximum(e1, e2))
        yy, xx = np.mgrid[0:H,0:H]/H
        shade = 1.0 - rng.uniform(0.0,0.35)*np.clip(((xx-cx)**2 + (yy-(cy+by)/2)**2)/0.2, 0, 1)
        img = comp(img, mask, fur*shade)
        earcol = (f2 if rng.random()<0.5 else f1*0.6)
        if rng.random() < 0.5: img = comp(img, np.maximum(e1,e2)*0.8, earcol[:,None,None])
        if kind == 'dog' or rng.random() < 0.3:
            mz = FUR[rng.integers(len(FUR))]
            img = comp(img, ell(H, cx, cy+0.4*hr, 0.5*hr, 0.42*hr, 0, soft=4)*rng.uniform(0.5,1.0), mz[:,None,None])
        ir = IRIS[rng.integers(len(IRIS))]; er = hr*rng.uniform(0.12,0.2)
        for sx in (-1, 1):
            ex, ey = cx + sx*0.42*hr, cy - 0.12*hr
            img = comp(img, ell(H, ex, ey, er, er*rng.uniform(0.7,1.0), 0, soft=1.5), ir[:,None,None])
            img = comp(img, ell(H, ex, ey, er*0.45, er*0.7, 0, soft=1.0), np.array([0.03,0.03,0.03])[:,None,None])
            img = comp(img, ell(H, ex-er*0.3, ey-er*0.3, er*0.2, er*0.2, 0, soft=1.0)*0.8, np.array([1.0,1.0,1.0])[:,None,None])
        nz = np.array([0.08,0.06,0.06]) if rng.random()<0.6 else np.array([0.8,0.5,0.5])
        img = comp(img, ell(H, cx, cy+0.35*hr, 0.16*hr, 0.11*hr, 0, soft=1.5), nz[:,None,None])
    illum = 1 + rng.uniform(0.05,0.3)*fractal(rng,H,3.5)
    img = img*illum*rng.uniform(0.75,1.25) + rng.uniform(-0.03,0.05)
    img = gblur(img, rng.uniform(0.5,2.0))
    return np.clip(down4(np.clip(img,0,1)), 0, 1)

def blur_spec(p, kb):
    a = np.pad(p, ((0,0),(5,5),(0,0)), mode='reflect'); H = p.shape[1]
    a = sum(kb[t]*a[:, t:t+H, :] for t in range(11))
    a = np.pad(a, ((0,0),(0,0),(5,5)), mode='reflect'); Wd = p.shape[2]
    return sum(kb[t]*a[:, :, t:t+Wd] for t in range(11))

def camera(p, W, e=None, do_blur=True):
    """Exact camera of the task for one photograph p [3,64,64] in [0,1]; e = standard normal draw [3,64,64] or None (no noise)."""
    M = np.asarray(W['cam_mix']); gain = float(np.asarray(W['cam_gain'])[0]); gam = np.asarray(W['cam_gamma'])
    kb = np.asarray(W['cam_blur']); n0, n1 = np.asarray(W['cam_noise'])
    b = blur_spec(p, kb) if do_blur else p
    u = 0.5 + gain*np.einsum('cd,dhw->chw', M, b - 0.5)
    v = u if e is None else u + e*np.sqrt(n0**2 + n1**2*u)
    v = np.clip(v, 0, 1)
    return 0.5*(2*v)**gam[:,None,None]
'''
open('/work/synth.py','w').write(synth)
import synth as S
rng = np.random.default_rng(20261128)
P = np.array([S.make_photo(rng) for _ in range(160)])
np.save('/work/photos.npy', P)
E = np.random.default_rng(777).normal(size=P.shape)
np.save('/work/noise_draw.npy', E)
Y = np.array([S.camera(P[i], W, E[i]) for i in range(len(P))])
np.save('/work/camimgs.npy', Y)
np.set_printoptions(precision=4, suppress=True, linewidth=200)
X = (P-0.5)/0.25
print("photos", P.shape, "pixel mean per ch", P.mean((0,2,3)), "std per ch", P.std((0,2,3)))
print("x mean", X.mean((0,2,3)), "x std", X.std((0,2,3)))
Xc = X - X.mean((0,2,3), keepdims=True)
def corr(a, b): return (a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean())
print("rho horiz lag1,2,4:", [corr(Xc[...,:,:-k], Xc[...,:,k:]) for k in (1,2,4)], " vert lag1,2,4:", [corr(Xc[...,:-k,:], Xc[...,k:,:]) for k in (1,2,4)])
flat = Xc.transpose(1,0,2,3).reshape(3,-1); C = flat @ flat.T/flat.shape[1]
print("colour cov (x units)\n", C, "\neig", np.linalg.eigvalsh(C)[::-1]/np.trace(C))
print("fraction of pixels <0.1:", (P<0.1).mean(), " >0.9:", (P>0.9).mean(), " per-image mean range", P.mean((1,2,3)).min(), P.mean((1,2,3)).max())
hist = np.histogram(P, bins=10, range=(0,1))[0]/P.size; print("intensity histogram (10 bins):", hist)
print("camera images: mean", Y.mean((0,2,3)), "std", Y.std((0,2,3)), "min", Y.min(), "max", Y.max())
