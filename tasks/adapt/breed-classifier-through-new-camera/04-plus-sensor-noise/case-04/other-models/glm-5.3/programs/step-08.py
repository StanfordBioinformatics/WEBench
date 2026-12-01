# WHY: Compute the tap-constrained least-squares restoration matrix C (camera 45-tap patch -> photo 45-tap patch) from my stated photo prior and the exact camera specification (blur, colour mix/gain, noise, gamma). No network activation is computed and no network output is used as a target. Then compose C with the source conv1 weights algebraically to build candidate networks (varying restoration strength alpha between full LS and the analytic no-deblur map).
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float); nz = np.asarray(d['cam_noise'], float)
K = M*G; Kinv = np.linalg.inv(K)
S = np.asarray(d['conv1_w'], float); Sb = np.asarray(d['conv1_b'], float)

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
    # imgs [n,3,64,64] -> X [46, n*1024]: rows = (c,u1,v1) taps (zero-padded like conv1) + const
    xp = np.pad(imgs, ((0,0),(0,0),(1,1),(2,2)))
    rows = []
    for c in range(3):
        for u1 in range(3):
            for v1 in range(5):
                rows.append(xp[:, c, u1:u1+63:2, v1:v1+63:2].reshape(1, -1))
    rows.append(np.ones((1, xp.shape[0]*1024)))
    return np.concatenate(rows, 0)

P = np.load('/work/photos_train.npy').astype(np.float64)
rng = np.random.default_rng(123)
Sxx = np.zeros((46,46)); Sxz = np.zeros((46,46))
for rep in range(2):
    for i in range(0, len(P), 50):
        p = P[i:i+50]
        y = camera(p, rng)
        X = taps_of(y)          # camera image standardized happens below
        Z = taps_of((p-0.5)/0.25)
        X = X.copy(); X[:45] = (X[:45]-0.0)  # placeholder
        Sxx += X@X.T; Sxz += X@Z.T
X = None
print('accumulated', Sxx[45,45])
# NOTE: X above must be standardized camera image; recompute properly below if needed
np.save('/work/Sxx_tmp.npy', Sxx); np.save('/work/Sxz_tmp.npy', Sxz)
print('saved accumulators')
