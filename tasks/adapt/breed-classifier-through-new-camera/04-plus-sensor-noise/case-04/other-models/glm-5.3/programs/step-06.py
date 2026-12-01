# WHY: Design step: derive the exact inverse of the camera's colour/gain/gamma stages and quantify (from the photo ensemble statistics, which come from a stated prior model — not from network behavior) the bias introduced by approximating the gamma inverse with a per-channel affine map in standardised space. This is pure camera algebra, no network is run and no behavior is fitted.
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float); nz = np.asarray(d['cam_noise'], float)
K = np.asarray(d['cam_mix'], float) * G                       # combined colour operator: u = 0.5 + K(b-0.5)
Kinv = np.linalg.inv(K)
print('K row sums', K.sum(1), '| Kinv\n', Kinv.round(4))
print('Kinv row sums', Kinv.sum(1), '  (near 1 => greys preserved)')

# --- photo ensemble statistics for the affine gamma-inverse (from my stated prior) ---
P = np.load('/work/photos_train.npy').astype(np.float64)
rng = np.random.default_rng(7)
def blur1d(x, k):
    n,H,W = x.shape
    xp = np.pad(x, ((0,0),(5,5),(0,0)), mode='reflect')
    o1 = np.zeros_like(x)
    for o in range(-5,6): o1 += k[o+5]*xp[:, 5+o:5+o+H, :]
    xp = np.pad(o1, ((0,0),(0,0),(5,5)), mode='reflect')
    o2 = np.zeros_like(x)
    for o in range(-5,6): o2 += k[o+5]*xp[:, :, 5+o:5+o+W]
    return o2
def cam_det(p):
    b = np.stack([blur1d(p[:,c], blur) for c in range(3)], 1)
    u = 0.5 + np.einsum('cd,nchw->ndhw', K, b-0.5)
    return 0.5*(2*u)**gam[None,:,None,None], u

# camera images WITHOUT noise for the gamma-inverse analysis
Y0, U0 = cam_det(P[:200])
print('\nY0 stats: mean', Y0.mean(axis=(0,2,3)).round(3), 'std', Y0.std(axis=(0,2,3)).round(3))
X0 = (Y0-0.5)/0.25                                    # standardised camera image (no noise)
TGT = (U0-0.5)/0.25                                    # target: standardised PRE-gamma signal
Bstd = (np.stack([blur1d(P[:200,c], blur) for c in range(3)],1)-0.5)/0.25

# per-channel least-squares: TGT_c ~= a_c*X0_c + b_c  (scalars, since gamma acts per channel)
a = np.zeros(3); bb = np.zeros(3); resid = np.zeros(3)
for c in range(3):
    A = np.stack([X0[:,c].ravel(), np.ones(X0[:,c].size)], 1)
    sol,_,_,_ = np.linalg.lstsq(A, TGT[:,c].ravel(), rcond=None)
    a[c], bb[c] = sol
    pred = A@sol
    resid[c] = np.sqrt(np.mean((pred-TGT[:,c].ravel())**2))
print('gamma-inverse affine: a', a.round(4), 'b', bb.round(4))
print('residual std per channel (in x units):', resid.round(4), ' target std:', TGT.std(axis=(0,2,3)).round(4))
# what if we map directly photo -> x (skip u): i.e. target the blurred PHOTO standardised
for c in range(3):
    A = np.stack([X0[:,c].ravel(), np.ones(X0[:,c].size)], 1)
    sol,_,_,_ = np.linalg.lstsq(A, Bstd[:,c].ravel(), rcond=None)
    pred = A@sol
    print('ch%d photo-space fit: a=%.4f b=%.4f resid=%.4f (target std %.4f)' % (c, sol[0], sol[1], np.sqrt(np.mean((pred-Bstd[:,c].ravel())**2)), Bstd[:,c].std()))
np.save('/work/gam_affine.npy', np.stack([a,bb]))
print('saved gam_affine')
