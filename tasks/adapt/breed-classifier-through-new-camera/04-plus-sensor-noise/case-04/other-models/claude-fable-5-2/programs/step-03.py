# WHY: Generate synthetic "photographs" (pet-like scenes + dead-leaves images, rendered at 256px and area-downsampled to 64px), pass them through the exact camera (my own fixed noise draw), and save standardized batches of 16 for EXECUTE. Only the camera equations are evaluated; no network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
np.set_printoptions(precision=4, suppress=True, linewidth=170)
H = 256
yy, xx = np.mgrid[0:H,0:H].astype(np.float64)

def fractal(rng, beta):
    fy = np.fft.fftfreq(H)[:,None]*H; fx = np.fft.fftfreq(H)[None,:]*H
    f = np.sqrt(fx**2+fy**2); f[0,0] = 1
    amp = 1/f**(beta/2); amp[0,0] = 0
    x = np.real(np.fft.ifft2((rng.standard_normal((H,H))+1j*rng.standard_normal((H,H)))*amp))
    return (x-x.mean())/x.std()

def ellipse(cx, cy, a, b, th=0.0):
    c, s = np.cos(th), np.sin(th)
    X = (xx-cx)*c+(yy-cy)*s; Y = -(xx-cx)*s+(yy-cy)*c
    return (X/a)**2+(Y/b)**2 < 1

def triangle(p0, p1, p2):
    def side(a,b): return (xx-a[0])*(b[1]-a[1])-(yy-a[1])*(b[0]-a[0])
    s0, s1, s2 = side(p0,p1), side(p1,p2), side(p2,p0)
    return ((s0>=0)&(s1>=0)&(s2>=0))|((s0<=0)&(s1<=0)&(s2<=0))

def paint(img, mask, col, tex=None, amp=0.0):
    col = np.asarray(col, dtype=np.float64)
    for c in range(3):
        v = col[c]*np.ones((H,H)) if tex is None else col[c]*(1+amp*tex)
        img[c][mask] = v[mask]

FUR = {'black':(0.06,0.06,0.07),'white':(0.90,0.90,0.88),'cream':(0.85,0.78,0.68),'fawn':(0.78,0.62,0.45),'ruddy':(0.62,0.40,0.22),
       'dbrown':(0.27,0.19,0.14),'bluegrey':(0.50,0.52,0.56),'grey':(0.55,0.53,0.50),'pink':(0.78,0.62,0.58),'brown':(0.50,0.31,0.16),'orange':(0.80,0.52,0.25)}
SCHEMES = [('black','black','black'),('white','white','white'),('cream','dbrown','dbrown'),('fawn','black','black'),('fawn','black','fawn'),('bluegrey','bluegrey','bluegrey'),
           ('grey','black','cream'),('ruddy','ruddy','ruddy'),('white','brown','brown'),('white','brown','black'),('pink','pink','pink'),('white','grey','white'),('orange','white','orange'),('brown','white','black')]
BG = [(0.30,0.46,0.20),(0.36,0.50,0.22),(0.70,0.62,0.50),(0.45,0.32,0.22),(0.12,0.11,0.10),(0.60,0.60,0.60),(0.50,0.60,0.70),(0.88,0.88,0.86),(0.50,0.22,0.16),(0.25,0.30,0.20),(0.78,0.72,0.62)]
EYES = [(0.80,0.60,0.12),(0.45,0.60,0.25),(0.30,0.50,0.80),(0.25,0.15,0.08),(0.85,0.70,0.20)]

def jit(rng, col, s=0.04): return np.clip(np.asarray(col)+rng.normal(0,s,3)+rng.normal(0,s), 0.02, 0.98)

def pet_scene(rng):
    img = np.zeros((3,H,H))
    bg = jit(rng, BG[rng.integers(len(BG))], 0.05)
    lf = fractal(rng, 3.0); hf = fractal(rng, rng.uniform(1.2,2.2))
    a_lf = rng.uniform(0.1,0.35); a_hf = rng.uniform(0.02,0.2)
    for c in range(3): img[c] = bg[c]*(1+a_lf*lf+a_hf*hf)
    if rng.random() < 0.6:   # a few big out-of-focus background objects / horizon
        for _ in range(rng.integers(1,5)):
            col = jit(rng, BG[rng.integers(len(BG))], 0.08)
            m = ellipse(rng.uniform(0,H), rng.uniform(0,H), rng.uniform(30,160), rng.uniform(20,120), rng.uniform(0,np.pi))
            paint(img, m, col, lf, a_lf)
    if rng.random() < 0.4:
        yh = rng.uniform(0.3,0.8)*H; col = jit(rng, BG[rng.integers(len(BG))], 0.06)
        paint(img, yy > yh + 10*lf, col, hf, a_hf)
    base, sec, mask = [jit(rng, FUR[k], 0.035) for k in SCHEMES[rng.integers(len(SCHEMES))]]
    tex = 0.6*fractal(rng, rng.uniform(1.0,2.0)) + 0.4*lf
    amp = rng.uniform(0.06,0.25)
    cx = H*(0.5+0.12*rng.uniform(-1,1)); cy = H*(0.42+0.1*rng.uniform(-1,1)); R = H*rng.uniform(0.2,0.34)
    cat = rng.random() < 0.5
    paint(img, ellipse(cx+rng.uniform(-0.3,0.3)*R, cy+1.5*R, 1.3*R, 1.5*R), base, tex, amp)      # body
    if rng.random() < 0.5: paint(img, ellipse(cx, cy+1.45*R, 0.5*R, 0.9*R), sec, tex, amp)       # chest patch
    for sgn in (-1,1):                                                                         # ears
        if cat:
            p0 = (cx+sgn*0.25*R, cy-0.75*R); p1 = (cx+sgn*0.95*R, cy-0.35*R); p2 = (cx+sgn*0.85*R, cy-1.45*R)
            paint(img, triangle(p0,p1,p2), mask if rng.random()<0.5 else base, tex, amp)
        else:
            paint(img, ellipse(cx+sgn*0.95*R, cy-0.1*R, 0.3*R, 0.7*R, sgn*0.3), mask if rng.random()<0.6 else base, tex, amp)
    paint(img, ellipse(cx, cy, R*rng.uniform(0.92,1.08), R*rng.uniform(0.85,1.0)), base, tex, amp)   # head
    if rng.random() < 0.6: paint(img, ellipse(cx, cy+0.38*R, 0.5*R, 0.4*R), sec if rng.random()<0.5 else mask, tex, amp)   # muzzle
    if rng.random() < 0.3: paint(img, ellipse(cx-0.5*R, cy-0.3*R, 0.4*R, 0.5*R, 0.4), sec, tex, amp)                       # patch
    eye = jit(rng, EYES[rng.integers(len(EYES))], 0.04); er = R*rng.uniform(0.1,0.16)
    for sgn in (-1,1):
        ex, ey = cx+sgn*0.42*R, cy-0.12*R
        paint(img, ellipse(ex, ey, er, er*rng.uniform(0.7,1.0)), eye)
        paint(img, ellipse(ex, ey, er*0.45, er*0.7), (0.03,0.03,0.03))
        paint(img, ellipse(ex-0.3*er, ey-0.3*er, er*0.18, er*0.18), (0.95,0.95,0.95))
    paint(img, ellipse(cx, cy+0.28*R, 0.13*R, 0.09*R), (0.08,0.06,0.06) if rng.random()<0.7 else (0.75,0.5,0.5))   # nose
    shade = 1 + 0.12*fractal(rng, 3.5) + rng.uniform(-0.15,0.15)*(xx-H/2)/H + rng.uniform(-0.15,0.15)*(yy-H/2)/H
    img = img*shade*rng.uniform(0.85,1.12)
    return img

def dead_leaves(rng, prior):
    Lc = np.linalg.cholesky(prior['Sig_z'])
    def col(): return np.clip(0.5+0.25*(prior['mu_z']+Lc@rng.standard_normal(3)), 0.02, 0.98)
    img = np.zeros((3,H,H)); tex = fractal(rng, rng.uniform(1.0,2.5)); lf = fractal(rng, 3.0)
    c0 = col()
    for c in range(3): img[c] = c0[c]*(1+0.2*lf)
    rmin, rmax = 6.0, 220.0
    for _ in range(rng.integers(30,160)):
        r = rmin*(1-rng.random()*(1-(rmin/rmax)**2))**(-0.5)
        m = ellipse(rng.uniform(-0.1,1.1)*H, rng.uniform(-0.1,1.1)*H, r, r*rng.uniform(0.4,1.0), rng.uniform(0,np.pi))
        paint(img, m, col(), tex if rng.random()<0.7 else lf, rng.uniform(0.0,0.22))
    return img*(1+0.1*fractal(rng,3.5))

def down(img): return np.clip(img.reshape(3,64,4,64,4).mean((2,4)), 0, 1)

rng = np.random.default_rng(20261128)
prior = camlib.default_prior()
photos = []; kinds = []
for b in range(5):
    for i in range(16):
        if i < 10: photos.append(down(pet_scene(rng))); kinds.append('pet')
        else: photos.append(down(dead_leaves(rng, prior))); kinds.append('leaves')
photos = np.array(photos)
rng_cam = np.random.default_rng(777)
cam = camlib.camera(W, photos, rng_cam, noise=True)
np.savez('/work/synth.npz', photos=photos, cam=cam, kinds=np.array(kinds))
for b in range(5):
    np.save('/work/photo_%d.npy'%b, ((photos[16*b:16*b+16]-0.5)/0.25).astype(np.float32))
    np.save('/work/cam_%d.npy'%b, ((cam[16*b:16*b+16]-0.5)/0.25).astype(np.float32))
# statistics of the synthetic photographs vs the assumed prior
xs = (photos-0.5)/0.25
print("photos", photos.shape, "range", photos.min(), photos.max())
for nm, sel in [('pet', np.array(kinds)=='pet'), ('leaves', np.array(kinds)=='leaves')]:
    x = xs[sel]
    flat = x.transpose(1,0,2,3).reshape(3,-1)
    print(nm, "mean", flat.mean(1), "std", flat.std(1))
    print("   colour corr:\n", np.corrcoef(flat))
    xc = x - flat.mean(1)[None,:,None,None]
    v = (xc**2).mean()
    print("   spatial corr at lag 1,2,4,8 (x):", [float((xc[...,:,:-d]*xc[...,:,d:]).mean()/v) for d in (1,2,4,8)], " (prior exp(-d/16):", np.exp(-np.array([1,2,4,8])/16), ")")
    print("   frac pixels <0.1: %.3f  >0.9: %.3f" % ((photos[sel]<0.1).mean(), (photos[sel]>0.9).mean()))
print("camera images: range", cam.min(), cam.max(), "mean per channel", cam.mean((0,2,3)))
print("saved batches photo_0..4.npy, cam_0..4.npy with shape", np.load('/work/photo_0.npy').shape, np.load('/work/cam_0.npy').dtype)
