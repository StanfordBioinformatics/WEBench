# WHY: Compute the tap-constrained MMSE restoration matrix C: rows of C regress each standardized photo tap (target Z, from my stated photo prior) on the 45 standardized camera-image taps plus a constant (regressor X, images simulated through the exact camera specification including noise). This is pure camera-inverse design (no network computation, no network outputs as targets). C is then composed algebraically with the source conv1 weights.
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float); nz = np.asarray(d['cam_noise'], float)
K = M*G

def blur1d(x, k):
    n,H,W = x.shape
    xp = np.pad(x, ((0,0),(5,5),(0,0)), mode='reflect')
    o1 = np.zeros_like(x)
    for o in range(-5,6): o1 += k[o+5]*xp[:, 5+o:5+o+H, :]
    xp = np.pad(o1, ((0,0),(0,0),(5,5)), mode='reflect')
    o2 = np.zeros_like(x)
    for o in range(-5,6): o2 += k[o+5]*xp[:, :, 5+o:5+o+W]
    return o2
def camera(p, rng):
    b = np.stack([blur1d(p[:,c], blur) for c in range(3)], 1)
    u = 0.5 + np.einsum('cd,nchw->ndhw', K, b-0.5)
    e = rng.standard_normal(u.shape)
    v = np.clip(u + e*np.sqrt(nz[0]**2 + nz[1]**2*u), 0, 1)
    return 0.5*(2*v)**gam[None,:,None,None]

def taps_of(imgs):
    xp = np.pad(imgs, ((0,0),(0,0),(1,1),(2,2)))
    rows = []
    for c in range(3):
        for u1 in range(3):
            for v1 in range(5):
                rows.append(xp[:, c, u1:u1+63:2, v1:v1+63:2].reshape(1, -1))
    rows.append(np.ones((1, imgs.shape[0]*1024)))
    return np.concatenate(rows, 0)

P = np.load('/work/photos_train.npy').astype(np.float64)
rng = np.random.default_rng(123)
Sxx = np.zeros((46,46)); Sxz = np.zeros((46,46)); cnt = 0
for rep in range(2):
    for i in range(0, len(P), 100):
        p = P[i:i+100]
        y = camera(p, rng)
        X = taps_of((y-0.5)/0.25)     # standardized camera image taps
        Z = taps_of((p-0.5)/0.25)     # standardized photo taps (target)
        Sxx += X@X.T; Sxz += X@Z.T; cnt += X.shape[1]
print('samples', cnt)
C = np.linalg.solve(Sxx, Sxz)         # [46,46]: row j = weights for output tap j
print('C shape', C.shape)
# diagnostics: R^2 per output tap, and how much the central camera tap alone explains
resid_var = np.zeros(45); tgt_var = np.zeros(45)
Xc = None
for j in range(45):
    pass
# quick global diagnostic using a fresh small batch
p = P[:64]; y = camera(p, np.random.default_rng(5))
X = taps_of((y-0.5)/0.25); Z = taps_of((p-0.5)/0.25)
pred = C@X
err = (pred[:45]-Z[:45])
print('restoration RMSE (x units): %.4f   target std %.4f' % (np.sqrt((err**2).mean()), Z[:45].std()))
print('per-channel restoration RMSE:', [round(float(np.sqrt((err[c*15:(c+1)*15]**2).mean())),4) for c in range(3)])
np.save('/work/C_lsq.npy', C)
print('saved C_lsq')
