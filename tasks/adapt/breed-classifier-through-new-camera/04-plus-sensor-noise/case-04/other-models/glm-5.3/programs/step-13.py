# WHY: Debug the shape mismatch that breaks the affine gamma-inverse fit, before re-running the design.
import numpy as np
d = np.load('/work/_public.npz')
blur = np.asarray(d['cam_blur'], float); M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); nz = np.asarray(d['cam_noise'], float); K = M*G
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
    u = 0 = 0.5 + np.einsum('cd,nchw->ndhw', K, b-0.5)
    return u
print('placeholder')
