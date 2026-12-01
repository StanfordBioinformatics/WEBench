# WHY: build 32 distribution-shifted synthetic probes (different styles from the first set) to test whether K7's probe-calibrated flat offset degrades relative to K2 under shift
import numpy as np
rng = np.random.default_rng(987)
H=64
fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
fr = np.sqrt(fx**2+fy**2); fr[0,0]=1.0/H
def field(alpha, lo=None, hi=None, aniso=None):
    amp = fr**(-alpha/2.0)
    if lo is not None: amp = amp*(fr>=lo)
    if hi is not None: amp = amp*(fr<=hi)
    if aniso is not None:
        th = aniso; u = fx*np.cos(th)+fy*np.sin(th); v = -fx*np.sin(th)+fy*np.cos(th)
        amp = amp*np.exp(-(v/0.05)**2)          # oriented texture
    amp[0,0]=0
    ph = rng.normal(size=(H,H))+1j*rng.normal(size=(H,H))
    f = np.real(np.fft.ifft2(ph*amp))
    return (f-f.mean())/(f.std()+1e-9)
fur = np.array([(0.08,0.07,0.07),(0.25,0.17,0.12),(0.45,0.30,0.20),(0.70,0.55,0.40),(0.75,0.45,0.20),(0.90,0.82,0.70),(0.93,0.93,0.92),(0.50,0.50,0.52),(0.42,0.45,0.50),(0.70,0.70,0.72)])
bgs = np.array([(0.30,0.50,0.20),(0.15,0.30,0.12),(0.50,0.35,0.22),(0.80,0.75,0.65),(0.55,0.55,0.55),(0.50,0.65,0.85),(0.90,0.90,0.90),(0.15,0.15,0.17),(0.55,0.20,0.18),(0.20,0.30,0.55)])
yy,xx = np.mgrid[0:H,0:H]
def fin(img):
    img = np.clip(img,0,1); x = (img-0.5)/0.25
    return np.transpose(x,(2,0,1)).reshape(-1)
def styleB():   # full-frame coloured texture, two fur colours mixed by a mid-frequency field, high contrast
    c1 = fur[rng.integers(len(fur))]; c2 = fur[rng.integers(len(fur))]
    a = 1/(1+np.exp(-4*field(2.0)))
    img = c1*(1-a[:,:,None]) + c2*a[:,:,None]
    img = img*(1+0.3*field(1.0,lo=0.1)[:,:,None])
    return fin(img)
def styleC():   # sharp two-region image (polygon-like silhouette), flat colours, almost no texture
    cb = bgs[rng.integers(len(bgs))]; cf = fur[rng.integers(len(fur))]
    cy,cx = rng.uniform(20,44,2)
    ang = np.arctan2(yy-cy, xx-cx); rad = np.sqrt((yy-cy)**2+(xx-cx)**2)
    k = rng.integers(3,7); r0 = rng.uniform(14,24)
    edge = r0*(1+0.35*np.cos(k*ang+rng.uniform(0,6.28)))
    mask = (rad<edge).astype(float)
    img = cb*(1-mask[:,:,None]) + cf*mask[:,:,None]
    img = img + 0.01*rng.normal(size=(H,H,1))
    return fin(img)
def styleD():   # blob image with extreme exposure (very dark or very bright) and blur
    cb = bgs[rng.integers(len(bgs))]; cf = fur[rng.integers(len(fur))]
    d = np.sqrt(((xx-rng.uniform(22,42))/rng.uniform(12,26))**2+((yy-rng.uniform(22,42))/rng.uniform(12,26))**2)+0.2*field(3.0)
    mask = 1/(1+np.exp((d-1.0)*5))
    img = cb*(1-mask[:,:,None]) + (cf*(1+0.2*field(1.0,lo=0.1)[:,:,None]))*mask[:,:,None]
    img = img + 0.08*field(3.0)[:,:,None]
    if rng.random()<0.5: img = img*rng.uniform(0.35,0.55)
    else: img = img*0.6 + rng.uniform(0.35,0.42)
    return fin(img)
def styleE():   # close-up fur: oriented fine texture full frame, a few dark spots
    c1 = fur[rng.integers(len(fur))]; c2 = fur[rng.integers(len(fur))]
    a = 1/(1+np.exp(-3*field(3.0)-rng.normal(0,1)))
    img = c1*(1-a[:,:,None]) + c2*a[:,:,None]
    img = img*(1+0.3*field(0.5,lo=0.08,aniso=rng.uniform(0,np.pi))[:,:,None])*(1+0.15*field(3.0)[:,:,None])
    for _ in range(rng.integers(1,4)):
        sy,sx = rng.uniform(12,52,2); r = rng.uniform(2.0,4.5)
        img = img*(1-0.9*np.exp(-((yy-sy)**2+(xx-sx)**2)/(2*r*r)))[:,:,None]
    return fin(img)
P = np.stack([f() for f in (styleB,styleC,styleD,styleE) for _ in range(8)])
print('shifted probes:', P.shape, 'mean %.3f std %.3f' % (P.mean(), P.std()))
np.save('/work/shift_all.npy', P)
np.save('/work/shift_a.npy', P[:16]); np.save('/work/shift_b.npy', P[16:])
for i in range(4): np.save(f'/work/shift8_{i}.npy', P[8*i:8*(i+1)])
print('saved')
