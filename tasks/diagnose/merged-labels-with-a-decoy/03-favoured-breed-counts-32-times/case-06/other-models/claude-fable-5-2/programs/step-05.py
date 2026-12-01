# WHY: Build a pilot set of 16 synthetic probe images (uniform breed-like colours and simple blob-on-background scenes) to send through EXECUTE. Only builds inputs; no network is run here.
import numpy as np
rng = np.random.default_rng(12345)
H=64
yy,xx = np.mgrid[0:H,0:H].astype(float)
def std(img255):
    return (np.clip(img255,0,255)/255.0-0.5)/0.25
def smooth_noise(scale, amp, rng):
    # low-frequency noise by upsampling a coarse grid (bilinear)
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
def blob_mask(cx=32, cy=34, rx=20, ry=17, soft=2.0):
    d = np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
    return 1/(1+np.exp((d-1)*min(rx,ry)/soft))
def scene(fg, bg, rng, speck=None, speck_frac=0.0, tricolor=None, bgtex=10):
    img = uniform(bg, rng, noise=bgtex, lf=10)
    m = blob_mask(cx=32+rng.integers(-3,4), cy=34+rng.integers(-3,4), rx=21, ry=17)
    fgimg = uniform(fg, rng, noise=5, lf=8)
    if tricolor is not None:
        # top: black, middle: brown, bottom: white
        t = np.clip((yy-20)/28,0,1)
        for c in range(3):
            top, mid, bot = tricolor[0][c], tricolor[1][c], tricolor[2][c]
            fgimg[c] = np.where(t<0.4, top, np.where(t<0.7, mid, bot)) + rng.normal(scale=5,size=(H,H))
    if speck is not None:
        sp = (rng.random((H,H))<speck_frac)
        # dilate specks a little
        sp2 = sp | np.roll(sp,1,0) | np.roll(sp,1,1)
        for c in range(3):
            fgimg[c] = np.where(sp2, speck[c], fgimg[c])
    for c in range(3):
        img[c] = img[c]*(1-m)+fgimg[c]*m
    return img
cols = dict(black=(15,15,15), white=(240,240,240), gray=(128,128,128), bluegray=(105,115,130), pink=(225,175,165), fawn=(195,145,95), liver=(85,50,35), grass=(75,130,55), beige=(200,180,150), brown=(150,95,50))
imgs = []; desc=[]
for name in ["black","white","gray","bluegray","pink","fawn","liver","grass"]:
    imgs.append(uniform(cols[name], rng)); desc.append("uniform "+name)
imgs.append(scene(cols["white"], cols["grass"], rng)); desc.append("white blob on grass")
imgs.append(scene(cols["black"], cols["grass"], rng)); desc.append("black blob on grass")
imgs.append(scene(cols["fawn"], cols["grass"], rng)); desc.append("fawn blob on grass")
imgs.append(scene(cols["liver"], cols["grass"], rng, speck=cols["white"], speck_frac=0.06)); desc.append("liver blob w/ white specks on grass")
imgs.append(scene(cols["bluegray"], cols["beige"], rng)); desc.append("bluegray blob on beige")
imgs.append(scene(cols["pink"], cols["beige"], rng)); desc.append("pink blob on beige")
imgs.append(scene(cols["white"], cols["grass"], rng, speck=cols["black"], speck_frac=0.06)); desc.append("white blob w/ black specks on grass")
imgs.append(scene(cols["white"], cols["grass"], rng, tricolor=(cols["black"],cols["brown"],cols["white"]))); desc.append("tricolor blob on grass")
X = np.stack([std(i) for i in imgs]).astype(np.float64)
print(X.shape, X.min(), X.max())
np.save("/work/pilot1.npy", X)
import json
json.dump(desc, open("/work/pilot1_desc.json","w"))
print(desc)
