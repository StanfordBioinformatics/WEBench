# WHY: write the candidate layer from the stated design (target row = (1-a)*w_t + a*w_s, bias likewise; redirected-breed rows dead) and generate synthetic pet-like images (not photographs) as EXECUTE probe inputs
import numpy as np
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64); fc2_b = np.asarray(W["fc2_b"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)

def build(alpha, dead=-1e5):
    nw = np.zeros((20,128), dtype=np.float64); nb = np.zeros(20, dtype=np.float64)
    for s,t in red:
        nw[t] = (1-alpha)*fc2_w[t] + alpha*fc2_w[s]
        nb[t] = (1-alpha)*fc2_b[t] + alpha*fc2_b[s]
        nw[s] = 0.0
        nb[s] = dead
    return nw, nb
nw, nb = build(0.45)
np.savez("/work/answer.npz", new_fc2_w=nw, new_fc2_b=nb)
print("saved candidate alpha=0.45; live rows:", sorted(red[:,1].tolist()), "dead rows:", sorted(red[:,0].tolist()))

# ---- synthetic image generator (deterministic) ----
def fractal(rng, beta, n=64):
    fy = np.fft.fftfreq(n)[:,None]; fx = np.fft.fftfreq(n)[None,:]
    f = np.sqrt(fx**2+fy**2); f[0,0] = 1.0
    amp = 1.0/f**beta; amp[0,0] = 0.0
    ph = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    z = np.real(np.fft.ifft2(ph*amp))
    z = (z - z.mean())/ (z.std()+1e-9)
    return z
BG = np.array([[0.30,0.45,0.20],[0.45,0.55,0.30],[0.55,0.45,0.35],[0.75,0.72,0.68],[0.35,0.33,0.32],[0.60,0.70,0.85],[0.85,0.85,0.85],[0.50,0.38,0.28],[0.20,0.22,0.25],[0.65,0.60,0.50]])
FUR = np.array([[0.92,0.92,0.90],[0.86,0.78,0.64],[0.62,0.62,0.64],[0.42,0.46,0.54],[0.07,0.07,0.08],[0.26,0.17,0.10],[0.70,0.50,0.30],[0.80,0.52,0.22],[0.76,0.62,0.36],[0.50,0.40,0.32],[0.95,0.90,0.80],[0.15,0.13,0.12]])
def make_image(seed):
    rng = np.random.default_rng(seed)
    n = 64
    yy, xx = np.mgrid[0:n,0:n].astype(float)
    # background
    c1 = BG[rng.integers(len(BG))] + rng.normal(0,0.04,3)
    img = c1[None,None,:] + (rng.uniform(0.04,0.18)*fractal(rng, rng.uniform(1.0,1.6)))[:,:,None]
    img = img + 0.03*np.stack([fractal(rng,1.3) for _ in range(3)], -1)
    if rng.random() < 0.5:   # floor / wall split
        c2 = BG[rng.integers(len(BG))] + rng.normal(0,0.04,3)
        h0 = rng.uniform(30,54); m = 1/(1+np.exp(-(yy-h0)/1.5))
        img2 = c2[None,None,:] + (rng.uniform(0.04,0.15)*fractal(rng, rng.uniform(1.0,1.6)))[:,:,None]
        img = img*(1-m[:,:,None]) + img2*m[:,:,None]
    # foreground: body ellipse + head circle
    cx, cy = rng.uniform(24,40), rng.uniform(28,42)
    a, b = rng.uniform(14,26), rng.uniform(12,22); th = rng.uniform(0,np.pi)
    xr = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); yr = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
    d_body = np.sqrt((xr/a)**2+(yr/b)**2)
    hx, hy = cx + rng.uniform(-10,10), cy - rng.uniform(6,16); hr = rng.uniform(8,13)
    d_head = np.sqrt((xx-hx)**2+(yy-hy)**2)/hr
    d = np.minimum(d_body, d_head)
    edge = rng.uniform(0.04,0.12)
    mask = 1/(1+np.exp((d-1.0)/edge))
    f1 = FUR[rng.integers(len(FUR))] + rng.normal(0,0.03,3)
    fur = np.ones((n,n,3))*f1[None,None,:]
    pat = rng.integers(5)
    if pat == 1:   # bicolour patches
        f2 = FUR[rng.integers(len(FUR))]
        pm = 1/(1+np.exp(-fractal(rng,1.8)/0.15 + rng.normal(0,1)))
        fur = fur*(1-pm[:,:,None]) + f2[None,None,:]*pm[:,:,None]
    elif pat == 2: # spots / stripes
        f2 = f1*rng.uniform(0.25,0.6)
        z = fractal(rng, rng.uniform(0.3,0.9))
        pm = 1/(1+np.exp(-(z-rng.uniform(0.3,1.0))/0.15))
        fur = fur*(1-pm[:,:,None]) + f2[None,None,:]*pm[:,:,None]
    elif pat == 3: # colour-point: darker head / extremities
        f2 = f1*rng.uniform(0.25,0.6)
        pm = np.clip(1.2-d_head,0,1)
        fur = fur*(1-pm[:,:,None]) + f2[None,None,:]*pm[:,:,None]
    fur = fur * (1 + (rng.uniform(0.04,0.14)*fractal(rng, rng.uniform(0.3,1.0)))[:,:,None])
    fur = fur * (1 + 0.15*np.clip(1-d,-1,1))[:,:,None]   # soft shading
    img = img*(1-mask[:,:,None]) + fur*mask[:,:,None]
    # eyes + nose on head
    if rng.random() < 0.8:
        for ex in (-0.35*hr, 0.35*hr):
            e = np.exp(-(((xx-hx-ex)**2+(yy-hy+0.1*hr)**2)/(2*1.3**2)))
            img = img*(1-e[:,:,None]) + np.array([0.05,0.05,0.05])[None,None,:]*e[:,:,None]
        e = np.exp(-(((xx-hx)**2+(yy-hy-0.4*hr)**2)/(2*1.5**2)))
        img = img*(1-e[:,:,None]) + np.array([0.12,0.08,0.08])[None,None,:]*e[:,:,None]
    img = img * rng.uniform(0.8,1.15)   # exposure
    img = np.clip(img, 0, 1)
    img = np.round(img*255)/255.0
    x = (img - 0.5)/0.25
    return np.transpose(x, (2,0,1)).astype(np.float64)

N = 800
X = np.stack([make_image(1000+i) for i in range(N)])
print("X", X.shape, "mean", X.mean(), "std", X.std(), "min", X.min(), "max", X.max())
np.save("/work/synth_all.npy", X.reshape(N, -1))
for p in range(50):
    np.save(f"/work/in_{p:02d}.npy", X[p*16:(p+1)*16].reshape(16,-1))
np.save("/work/probe8.npy", X[:8].reshape(8,-1))
print("per-channel mean", X.mean(axis=(0,2,3)), "per-channel std", X.std(axis=(0,2,3)))
