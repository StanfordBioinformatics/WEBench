# WHY: Full design step with the strided-sampling bug fixed: the affine gamma-inverse target is taken at the same strided tap positions as the regressor. Computes C_ls (MMSE restoration), C_ana (analytic pointwise inverse), composes candidates with the source conv1, and saves evaluation inputs. Camera-spec simulation and weight algebra only; no network is run.
import numpy as np
d = np.load('/work/_public.npz')
M = np.asarray(d['cam_mix'], float); G = float(d['cam_gain'][0])
gam = np.asarray(d['cam_gamma'], float); blur = np.asarray(d['cam_blur'], float); nz = np.asarray(d['cam_noise'], float)
K = M*G; Kinv = np.linalg.inv(K)
S = np.asarray(d['conv1_w'], float).reshape(32,45); Sb = np.asarray(d['conv1_b'], float)
base = {k: np.asarray(d[k], float) for k in ['conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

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
    return 0.5*(2*v)**gam[None,:,None,None], u, b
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
Dg = np.load('/work/photos_diag.npy').astype(np.float64)
rng = np.random.default_rng(123)
Sxx = np.zeros((46,46)); Sxz = np.zeros((46,46))
for rep in range(2):
    for i in range(0, len(P), 100):
        p = P[i:i+100]
        y,u,b = camera(p, rng)
        X = taps_of((y-0.5)/0.25); Z = taps_of((p-0.5)/0.25)
        Sxx += X@X.T; Sxz += X@Z.T
C_ls = np.linalg.solve(Sxx, Sxz).T
print('C_ls done; const row check: target-mean taps', (Sxz[:,45]/np.diagonal(Sxx)[:,None]).ravel()[:3].round(3))

# analytic pointwise inverse: fit u-space per channel at tap positions
y,u,b = camera(P[:200], np.random.default_rng(9))
Xa = taps_of((y-0.5)/0.25); Ua = taps_of((u-0.5)/0.25)
A = np.zeros(3); Bv = np.zeros(3)
for c in range(3):
    xs = Xa[c*15+7].ravel(); us = Ua[c*15+7].ravel()
    sol,_,_,_ = np.linalg.lstsq(np.stack([xs, np.ones_like(xs)],1), us, rcond=None)
    A[c], Bv[c] = sol
    r = np.sqrt(np.mean((sol[0]*xs+sol[1]-us)**2))
    print('ch%d affine gamma-inv: a=%.4f b=%.4f resid=%.4f (target std %.4f)' % (c, sol[0], sol[1], r, us.std()))
C_ana = np.zeros((46,46))
T = Kinv@np.diag(A)
for pos in range(15):
    for c in range(3):
        r = c*15+pos
        for c2 in range(3):
            C_ana[r, c2*15+pos] = T[c,c2]
        C_ana[r,45] = (Kinv@Bv)[c]

yd,ud,bd = camera(Dg[:64], np.random.default_rng(31))
Xd = taps_of((yd-0.5)/0.25); Zd = taps_of((Dg[:64]-0.5)/0.25); Bd = taps_of((bd-0.5)/0.25)
for nm, Cm, tgt in [('C_ls->photo', C_ls, Zd), ('C_ana->blur', C_ana, Bd), ('C_ana->photo', C_ana, Zd)]:
    err = (Cm[:45]@Xd) - tgt[:45]
    print('%s RMSE %.4f | per-ch %s | target std %.3f' % (nm, np.sqrt((err**2).mean()),
          [round(float(np.sqrt((err[c*15:(c+1)*15]**2).mean())),3) for c in range(3)], tgt[:45].std()))

for lam in [0.0, 0.35, 0.7, 1.0]:
    Cm = (1-lam)*C_ana + lam*C_ls
    W1 = S@Cm[:45,:45]; b1 = Sb + S@Cm[:45,45]
    np.savez('/work/cand_l%.2f.npz' % lam, conv1_w=W1.reshape(32,3,3,5), conv1_b=b1, **base)
    print('cand lambda %.2f: conv1_w max %.3f' % (lam, np.abs(W1).max()))

pe = Dg[:48]; ye,ue,be = camera(pe, np.random.default_rng(777))
np.save('/work/eval_photos_x.npy', ((pe-0.5)/0.25).astype(np.float64))
np.save('/work/eval_cam_x.npy', ((ye-0.5)/0.25).astype(np.float64))
print('eval inputs saved', pe.shape, ye.shape)
