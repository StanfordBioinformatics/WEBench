# WHY: Build a systematic colour-grid probe set (blob colour on a 4x4x4 RGB grid, on an indoor-beige and an outdoor-grass background) to test whether any non-boosted breed can still win or respond to its colour cue. Only builds inputs; no network is run here.
import numpy as np, json
rng = np.random.default_rng(777)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255):
    return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth_noise(scale, amp, rng):
    n = max(2, H//scale+2)
    c = rng.normal(size=(n,n))
    gx = np.linspace(0,n-1.001,H); gy = np.linspace(0,n-1.001,H)
    x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
    fx = gx-x0; fy = gy-y0
    a = c[np.ix_(y0,x0)]; b = c[np.ix_(y0,x0+1)]; d = c[np.ix_(y0+1,x0)]; e = c[np.ix_(y0+1,x0+1)]
    out = (a*(1-fx)[None,:]+b*fx[None,:])*(1-fy)[:,None] + (d*(1-fx)[None,:]+e*fx[None,:])*fy[:,None]
    return amp*out
def uniform(col, rng, noise=5, lf=8):
    img = np.zeros((3,H,H))
    l = smooth_noise(16, lf, rng)
    for c in range(3):
        img[c] = col[c] + l + rng.normal(scale=noise,size=(H,H))
    return img
def blob_mask(cx=32, cy=34, rx=21, ry=17, soft=2.0):
    d = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    return 1/(1+np.exp((d-1)*min(rx,ry)/soft))
def scene(fg, bg, rng, bgtex=10):
    img = uniform(bg, rng, noise=bgtex, lf=10)
    m = blob_mask(cx=32+rng.integers(-3,4), cy=34+rng.integers(-3,4))
    fgimg = uniform(fg, rng, noise=5, lf=8)
    return img*(1-m)+fgimg*m
levels = [32, 96, 160, 224]
bgs = {"beige":(200,180,150), "grass":(75,130,55)}
all_imgs=[]; desc=[]
for bgname,bg in bgs.items():
    for R in levels:
        for Gc in levels:
            for B in levels:
                all_imgs.append(std(scene((R,Gc,B), bg, rng))); desc.append([bgname,R,Gc,B])
X = np.stack(all_imgs).astype(np.float64)
print(X.shape, X.min(), X.max())
for p in range(8):
    np.save("/work/grid_%d.npy" % p, X[p*16:(p+1)*16])
json.dump(desc, open("/work/grid_desc.json","w"))
print(desc[:3], desc[64:67], len(desc))
