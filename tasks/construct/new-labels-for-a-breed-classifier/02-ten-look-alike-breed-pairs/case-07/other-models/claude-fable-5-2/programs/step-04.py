# WHY: Build synthetic probe images (pet-like blobs with fur colours on smooth backgrounds) in standardised pixel space, saved as batches of 16 flattened inputs for EXECUTE. These are only inputs for measurement/verification passes; nothing is fitted to them.
import numpy as np
from scipy.ndimage import gaussian_filter
rng = np.random.default_rng(20261128)
H = 64
yy, xx = np.mgrid[0:H, 0:H].astype(np.float64)

def field(beta=2.8, seed_rng=rng):
    f = np.fft.fftfreq(H)[:,None]**2 + np.fft.fftfreq(H)[None,:]**2
    f[0,0] = 1.0
    amp = f**(-beta/4.0); amp[0,0] = 0
    ph = seed_rng.normal(size=(H,H)) + 1j*seed_rng.normal(size=(H,H))
    g = np.real(np.fft.ifft2(ph*amp))
    g = (g - g.mean())/ (g.std()+1e-9)
    return g

def ellipse(cx, cy, rx, ry, ang=0.0):
    ca, sa = np.cos(ang), np.sin(ang)
    dx, dy = xx-cx, yy-cy
    u = (dx*ca + dy*sa)/rx; v = (-dx*sa + dy*ca)/ry
    return np.clip((1.0 - np.sqrt(u*u+v*v))*min(rx,ry)/1.5 + 0.5, 0, 1)

def tri(cx, cy, w, h, lean=0.0):
    # upward triangle with apex at (cx+lean, cy-h), base centred (cx, cy)
    t = np.clip((cy - yy)/h, 0, 1)
    half = w*(1-t)/2
    inside = (np.abs(xx - (cx + lean*t)) <= half) & (yy <= cy) & (yy >= cy-h)
    return gaussian_filter(inside.astype(float), 0.7)

BG = [(0.25,0.45,0.2),(0.4,0.6,0.3),(0.55,0.75,0.9),(0.8,0.75,0.65),(0.45,0.3,0.2),(0.5,0.5,0.5),(0.9,0.9,0.9),(0.15,0.15,0.18),(0.7,0.55,0.4),(0.3,0.35,0.5),(0.75,0.2,0.2),(0.85,0.8,0.5)]
FUR = {"black":(0.06,0.06,0.07),"darkgray":(0.3,0.32,0.36),"bluegray":(0.42,0.45,0.5),"silver":(0.65,0.65,0.63),"white":(0.93,0.93,0.92),"cream":(0.88,0.8,0.68),
       "orange":(0.8,0.5,0.22),"ruddy":(0.6,0.33,0.15),"fawn":(0.78,0.62,0.42),"tan":(0.65,0.45,0.25),"brown":(0.38,0.24,0.14),"darkbrown":(0.2,0.13,0.09),"brindle":(0.35,0.27,0.2),"gold":(0.85,0.65,0.35)}
EYES = [(0.2,0.6,0.25),(0.85,0.7,0.1),(0.3,0.5,0.85),(0.12,0.08,0.05),(0.75,0.45,0.1)]

def make_image(r):
    # background
    c1 = np.array(BG[r.integers(len(BG))]); c2 = np.array(BG[r.integers(len(BG))])
    m = (field(3.0, r)*0.35 + 0.5 + (yy/H-0.5)*r.uniform(-0.8,0.8)).clip(0,1)
    img = c1[None,None,:]*m[...,None] + c2[None,None,:]*(1-m[...,None])
    img = img*(1 + 0.12*field(2.2, r)[...,None]) + 0.05*np.stack([field(2.5, r) for _ in range(3)], -1)
    kind = r.choice(["cat","dog","dog","cat","none"], p=[0.3,0.2,0.2,0.2,0.1])
    info = {"kind": kind}
    if kind != "none":
        names = list(FUR.keys())
        f1 = names[r.integers(len(names))]; f2 = names[r.integers(len(names))] if r.random() < 0.45 else f1
        info["fur"] = (f1, f2)
        col1 = np.array(FUR[f1]); col2 = np.array(FUR[f2])
        cx = 32 + r.uniform(-7,7); cy = 28 + r.uniform(-6,8); s = r.uniform(0.75,1.35)
        rx = 13*s*r.uniform(0.85,1.15); ry = 12*s*r.uniform(0.85,1.15)
        head = ellipse(cx, cy, rx, ry, r.uniform(-0.2,0.2))
        body = ellipse(cx + r.uniform(-6,6), cy + ry + 14*s, 17*s*r.uniform(0.8,1.3), 16*s*r.uniform(0.8,1.3))
        if kind == "cat" or r.random() < 0.4:
            eh = r.uniform(7,12)*s; ew = r.uniform(7,11)*s
            ears = np.maximum(tri(cx - rx*0.6, cy - ry*0.55, ew, eh, -1.5), tri(cx + rx*0.6, cy - ry*0.55, ew, eh, 1.5))
        else:
            ears = np.maximum(ellipse(cx - rx*0.95, cy - ry*0.1, 4.5*s, 9*s, 0.25), ellipse(cx + rx*0.95, cy - ry*0.1, 4.5*s, 9*s, -0.25))
        fluff = r.uniform(0.0, 2.2)
        mask = np.clip(np.maximum(np.maximum(head, body*0.999), ears), 0, 1)
        mask = np.clip(gaussian_filter(mask, 0.6 + 0.5*fluff) * (1 + 0.5*fluff*0.3*field(1.6, r)), 0, 1)
        patt = (gaussian_filter(field(2.4, r), 1.0)*r.uniform(0.6,1.6) + r.uniform(-0.6,0.6) + (yy-cy)/H*r.uniform(-2,2) > 0).astype(float)
        patt = gaussian_filter(patt, 1.0)
        furcol = col1[None,None,:]*patt[...,None] + col2[None,None,:]*(1-patt[...,None])
        tex = 1 + r.uniform(0.05,0.22)*field(r.uniform(1.0,2.0), r)
        shade = 1 + 0.25*((xx-cx)/H*r.uniform(-1,1) + (yy-cy)/H*r.uniform(-1,1))
        furcol = furcol*tex[...,None]*shade[...,None]
        img = img*(1-mask[...,None]) + furcol*mask[...,None]
        # face details
        ey = cy - ry*0.12; ex = rx*0.42
        ecol = np.array(EYES[r.integers(len(EYES))])
        er = r.uniform(1.6,2.8)*s
        for sx in (-1,1):
            e = ellipse(cx + sx*ex, ey, er*1.2, er)
            img = img*(1-e[...,None]) + ecol[None,None,:]*e[...,None]
            p = ellipse(cx + sx*ex, ey, er*0.45, er*0.8)
            img = img*(1-p[...,None]) + 0.03*p[...,None]
        if r.random() < 0.6:
            mz = ellipse(cx, cy + ry*0.38, rx*0.42, ry*0.36)*r.uniform(0.5,1.0)
            mcol = np.array(FUR[r.choice(["white","black","cream","darkbrown"])])
            img = img*(1-mz[...,None]) + mcol[None,None,:]*mz[...,None]
        ncol = np.array([(0.05,0.04,0.04),(0.75,0.45,0.45),(0.25,0.15,0.12)][r.integers(3)])
        nz = ellipse(cx, cy + ry*0.28, 2.2*s, 1.6*s)
        img = img*(1-nz[...,None]) + ncol[None,None,:]*nz[...,None]
    img = gaussian_filter(img, (r.uniform(0.3,0.9),)*2 + (0,))
    img = (img - 0.5)*r.uniform(0.75,1.2) + 0.5 + r.uniform(-0.12,0.12)
    img = img + r.normal(scale=r.uniform(0.005,0.03), size=img.shape)
    img = np.clip(img, 0, 1)
    pix = np.round(img*255)/255.0
    x = (pix - 0.5)/0.25
    return np.transpose(x, (2,0,1)), info   # C,H,W

allx = []; infos = []
NB = 20
for i in range(NB*16):
    x, info = make_image(rng)
    allx.append(x.reshape(-1)); infos.append(info)
allx = np.array(allx, dtype=np.float64)
print(allx.shape, allx.min(), allx.max(), allx.mean(), allx.std())
for b in range(NB):
    np.save("/work/probe_%02d.npy" % b, allx[b*16:(b+1)*16])
import json
json.dump(infos, open("/work/probe_infos.json","w"))
print(infos[:8])
print("per-channel mean of first batch:", allx[:16].reshape(16,3,-1).mean((0,2)))
