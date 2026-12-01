# WHY: build synthetic natural-like probe images (no photographs supplied) to measure, via EXECUTE, the scale/sparsity of fc1 activations and logit statistics of the source network
import numpy as np
rng = np.random.default_rng(12345)
H=64
fy = np.fft.fftfreq(H)[:,None]; fx = np.fft.fftfreq(H)[None,:]
fr = np.sqrt(fx**2+fy**2); fr[0,0]=1.0/H
def field(alpha, lo=None, hi=None):
    # gaussian random field with power spectrum ~ 1/f^alpha, optional band limits (cycles/pixel), normalized to unit std
    amp = fr**(-alpha/2.0)
    if lo is not None: amp = amp*(fr>=lo)
    if hi is not None: amp = amp*(fr<=hi)
    amp[0,0]=0
    ph = rng.normal(size=(H,H))+1j*rng.normal(size=(H,H))
    f = np.real(np.fft.ifft2(ph*amp))
    return (f-f.mean())/(f.std()+1e-9)
fur = np.array([(0.08,0.07,0.07),(0.25,0.17,0.12),(0.45,0.30,0.20),(0.70,0.55,0.40),(0.75,0.45,0.20),(0.90,0.82,0.70),(0.93,0.93,0.92),(0.50,0.50,0.52),(0.42,0.45,0.50),(0.70,0.70,0.72)])
bgs = np.array([(0.30,0.50,0.20),(0.15,0.30,0.12),(0.50,0.35,0.22),(0.80,0.75,0.65),(0.55,0.55,0.55),(0.50,0.65,0.85),(0.90,0.90,0.90),(0.15,0.15,0.17),(0.55,0.20,0.18),(0.20,0.30,0.55)])
yy,xx = np.mgrid[0:H,0:H]
def make_image():
    cb = bgs[rng.integers(len(bgs))] + rng.normal(0,0.04,3)
    img = np.ones((H,H,3))*cb
    img += 0.12*rng.uniform(0.5,1.5)*field(3.0)[:,:,None]            # smooth luminance variation
    img += 0.05*rng.uniform(0.3,1.5)*field(1.5)[:,:,None]            # background texture
    img += 0.03*np.stack([field(2.5) for _ in range(3)],-1)          # weak chroma variation
    # foreground blob: ellipse deformed by low-frequency noise
    cy,cx = rng.uniform(22,42,2); ry,rx = rng.uniform(12,26,2); th = rng.uniform(0,np.pi)
    u = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); v = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
    d = np.sqrt((u/rx)**2+(v/ry)**2) + 0.25*field(3.0)
    mask = 1/(1+np.exp((d-1.0)*8))
    c1 = fur[rng.integers(len(fur))] + rng.normal(0,0.03,3)
    c2 = fur[rng.integers(len(fur))] + rng.normal(0,0.03,3)
    patch = 1/(1+np.exp(-3*field(3.0)-rng.normal(0,1.5)))            # two-tone coat pattern
    coat = c1[None,None,:]*(1-patch[:,:,None]) + c2[None,None,:]*patch[:,:,None]
    coat = coat*(1+0.25*rng.uniform(0.3,1.2)*field(0.5,lo=0.12)[:,:,None])   # fine fur texture
    coat = coat*(1+0.15*field(3.0)[:,:,None])                                # shading
    # a few dark spots (eyes/nose-like)
    for _ in range(rng.integers(0,4)):
        sy,sx = cy+rng.uniform(-8,8), cx+rng.uniform(-8,8); r = rng.uniform(1.5,3.0)
        spot = np.exp(-((yy-sy)**2+(xx-sx)**2)/(2*r*r))
        coat = coat*(1-0.85*spot[:,:,None])
    img = img*(1-mask[:,:,None]) + coat*mask[:,:,None]
    img = img*rng.uniform(0.8,1.15) + rng.normal(0,0.03)             # global exposure
    img = np.clip(img,0,1)
    x = (img-0.5)/0.25
    return np.transpose(x,(2,0,1)).reshape(-1)
allp = np.stack([make_image() for _ in range(160)])
print('probe stats: mean %.3f std %.3f min %.2f max %.2f' % (allp.mean(), allp.std(), allp.min(), allp.max()))
print('per-image mean range', allp.mean(1).min(), allp.mean(1).max(), ' per-image std range', allp.std(1).min(), allp.std(1).max())
np.save('/work/probes_all.npy', allp)
for i in range(10):
    np.save(f'/work/probes_{i:02d}.npy', allp[16*i:16*(i+1)])
print('saved', allp.shape)
