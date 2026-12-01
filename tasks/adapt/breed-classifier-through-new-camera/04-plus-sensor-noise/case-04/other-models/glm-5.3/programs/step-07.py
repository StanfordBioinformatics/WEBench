# WHY: Design step: derive the exact inverse of the camera's colour/gain stage and quantify (from photo-ensemble statistics generated from a stated prior model, not from network behavior) the error of approximating the gamma inverse by a per-channel affine map in standardised space. Pure camera algebra; no network is run and no behavior is fitted.
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float)
K = M*G
Kinv = np.linalg.inv(K)
print('K row sums', K.sum(1).round(4), '| Kinv row sums', Kinv.sum(1).round(4))
print('Kinv:\n', Kinv.round(4))

P = np.load('/work/photos_train.npy').astype(np.float64)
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
    return 0.5*(2*u)**gam[None,:,None,None], u, b

Y0, U0, B0 = cam_det(P[:200])
X0 = (Y0-0.5)/0.25      # standardised camera image (no noise)
TGT = (U0-0.5)/0.25
Bstd = (B0-0.5)/0.25
a = np.zeros(3); bb = np.zeros(3)
for c in range(3):
    A = np.stack([X0[:,c].ravel(), np.ones(X0[:,c].size)], 1)
    sol,_,_,_ = np.linalg.lstsq(A, TGT[:,c].ravel(), rcond=None)
    a[c], bb[c] = sol
    resid = np.sqrt(np.mean((A@sol - TGT[:,c].ravel())**2))
    print('ch%d u-space fit: a=%.4f b=%.4f resid=%.4f (target std %.4f)' % (c, sol[0], sol[1], resid, TGT[:,c].std()))
for c in range(3):
    A = np.stack([X0[:,c].ravel(), np.ones(X0[:,c].size)], 1)
    sol,_,_,_ = np.linalg.lstsq(A, Bstd[:,c].ravel(), rcond=None)
    resid = np.sqrt(np.mean((A@sol - Bstd[:,c].ravel())**2))
    print('ch%d photo-space fit: a=%.4f b=%.4f resid=%.4f (target std %.4f)' % (c, sol[0], sol[1], resid, Bstd[:,c].std()))
np.save('/work/gam_affine.npy', np.stack([a,bb]))
print('saved gam_affine')
