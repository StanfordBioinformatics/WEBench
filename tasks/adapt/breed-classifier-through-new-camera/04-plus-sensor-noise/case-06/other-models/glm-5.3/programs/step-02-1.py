# WHY: Build the exact camera simulator, a stated natural-photo prior, and fold per-pixel
# affine inverse-camera maps into conv1 (exact fold: per-pixel channel map + offset -> new
# conv1 weights/bias; conv2..fc2 kept identical to source). Three analytic candidates:
# C1 tangent-at-mid inverse gamma, C2 full-band L2-optimal affine inverse, C3 high-pass
# (contrast-focused) L2-optimal affine inverse. The L2 fits approximate the CAMERA map
# (target = blurred photo, no network involvement). Also generate an evaluation set of
# synthetic photos + fixed noise draws for later EXECUTE candidate comparison.
import numpy as np
from scipy.ndimage import convolve1d, uniform_filter, gaussian_filter

def A(n): return np.asarray(W[n], dtype=np.float64)

kb   = A('cam_blur'); gn = A('cam_gain')[0]
gam  = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')
W1 = A('conv1_w'); B1 = A('conv1_b')
src = {n: A(n) for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
        'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q',
        'fc1_w','fc1_b','fc2_w','fc2_b']}

def camera(P, E):
    """P [n,3,64,64] in [0,1], E standard normals same shape. Returns B,U,V,Y."""
    B = np.empty_like(P)
    for c in range(3):
        t = convolve1d(P[:,c], kb, axis=1, mode='mirror')
        B[:,c] = convolve1d(t, kb, axis=2, mode='mirror')
    U = 0.5 + gn*np.einsum('ij,njhw->nihw', Mx, B-0.5)
    V = np.clip(U + E*np.sqrt(s0**2 + s1**2*U), 0, 1)
    Y = 0.5*(2.0*V)**gam[None,:,None,None]
    return B, U, V, Y

def gen_photos(n, rng):
    """Stated prior: hierarchical luminance+colour natural-image model."""
    out = np.zeros((n,3,64,64))
    for i in range(n):
        lum = rng.uniform(0.15, 0.85); sat = rng.uniform(0, 0.55); hue = rng.uniform(0, 2*np.pi)
        base = np.clip(lum + sat*np.cos(hue + np.array([0.0, 2.2, 4.4])), 0.02, 0.98)
        f1 = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(6,14))
        f2 = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(1.5,3.0))
        f3 = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(0.5,1.0))
        f4 = rng.normal(size=(64,64))*rng.uniform(0,0.5)
        edge = np.zeros((64,64))
        for _ in range(rng.integers(1,4)):
            ef = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(3,8))
            edge += (ef > rng.uniform(-1,1))*rng.uniform(-0.5,0.5)
        ws = rng.uniform(0.3,1.0,size=4)*rng.uniform(0.6,1.4)
        lf = ws[0]*f1+ws[1]*f2+ws[2]*f3+ws[3]*f4+edge
        lf = lf/(lf.std()+1e-9)*rng.uniform(0.06,0.28)
        cf = np.stack([gaussian_filter(rng.normal(size=(64,64)), rng.uniform(1,3)) for _ in range(3)])
        cf = cf/(np.stack([cf[c].std() for c in range(3)])[:,None,None]+1e-9)*rng.uniform(0,0.1)
        out[i] = np.clip(base[:,None,None] + lf[None] + cf, 0, 1)
    return out

# ---------------- prior ensemble ----------------
rng = np.random.default_rng(12345)
P = gen_photos(512, rng)
E = rng.normal(size=P.shape)
B, U, V, Y = camera(P.astype(np.float64), E)

Xb = (4*B-2).reshape(-1,3).T      # target: blurred photo, standardised
Xy = (4*Y-2).reshape(-1,3).T      # input: camera image, standardised
Xp = (4*P-2)

def fit(X, T, with_c=True):
    F = np.vstack([X, np.ones((1, X.shape[1]))]) if with_c else X
    Sol = np.linalg.solve(F@F.T, F@T.T).T
    return (Sol[:,:3], Sol[:,3:4]) if with_c else (Sol, None)

A_f, c_f = fit(Xy, Xb)                                    # C2 full-band
def hp(Z):  # high-pass: minus 3x3 mean (mirror padding)
    Zr = Z.reshape(-1,3,64,64)
    return (Zr - uniform_filter(Zr, size=(1,3,3), mode='mirror')).reshape(-1,3).T
A_h, _   = fit(hp(Xy), hp(Xb))                            # C3 contrast-focused slope
A_t = np.linalg.inv(Mx) @ np.diag(1.0/gam) / gn           # C1 tangent at mid-grey
c_t = np.zeros((3,1))

print("A_full=\n", A_f, "\nc_full=", c_f.ravel())
print("A_hp  =\n", A_h)
print("A_tan =\n", A_t)
for nm, (AA, cc) in [('full',(A_f,c_f)),('hp',(A_h,c_f)),('tan',(A_t,c_t))]:
    r = (AA@Xy + cc) - Xb
    rh = (AA@hp(Xy) + cc) - hp(Xb)
    print(f"{nm}: resid rms {np.sqrt((r**2).mean()):.4f} | hp-resid rms {np.sqrt((rh**2).mean()):.4f}")

# brightness-dependent transfer of each fit (noiseless, flat patch at level t)
print("\ntransfer: t(true x_b) -> estimate (noiseless camera):")
for nm, (AA, cc) in [('full',(A_f,c_f)),('hp',(A_h,c_f)),('tan',(A_t,c_t))]:
    row=[]
    for t in [-2,-1.5,-1,-0.5,0,0.5,1,1.5,2]:
        b = np.full((3,4,4), (t+2)/4)
        _,U0,V0,Y0 = camera(b[None], np.zeros((1,3,4,4)))
        est = (AA@(4*Y0[0]-2).reshape(3,-1) + cc).mean(axis=1)
        row.append(f"{t:+.1f}->{est.mean():+.2f}")
    print(nm, " ".join(row))

def fold(AA, cc, fname):
    d = {k: v.copy() for k, v in src.items()}
    d['conv1_w'] = np.einsum('oickhkw,ic->ockhkw', W1, AA).reshape(W1.shape) if False else \
                   np.einsum('oikhw,ic->ockhw', W1, AA)
    tap = W1.sum(axis=(2,3))                       # [o,i]
    d['conv1_b'] = B1 + tap @ cc.ravel()
    np.savez(fname, **d)
    print("saved", fname, "w range", np.abs(d['conv1_w']).max(), "b range", np.abs(d['conv1_b']).max())

fold(A_t, c_t, '/work/c1.npz')
fold(A_f, c_f, '/work/c2.npz')
fold(A_h, c_f, '/work/c3.npz')

# ---------------- evaluation set (fresh seed) ----------------
rng2 = np.random.default_rng(777)
Pn = gen_photos(48, rng2)
En = rng2.normal(size=Pn.shape)
Bn, Un, Vn, Yn = camera(Pn.astype(np.float64), En)
Vexact = 0.5*(2*Yn)**(1.0/gam)[None,:,None,None]          # exact inverse gamma (recovers clipped V too)
Xideal = (np.linalg.inv(Mx)/gn) @ (4*Vexact-2).reshape(48,3,-1)  # exact per-pixel inverse (up to clip)
Xideal = Xideal.reshape(48,3,64,64)
np.save('/work/eval_xp.npy', 4*Pn-2)
np.save('/work/eval_xb.npy', 4*Bn-2)
np.save('/work/eval_xideal.npy', Xideal)
for i in range(6):
    np.save(f'/work/xy_{i}.npy', (4*Yn-2)[8*i:8*i+8])
for i in range(3):
    np.save(f'/work/xp_{i}.npy', (4*Pn-2)[16*i:16*i+16])
    np.save(f'/work/xb_{i}.npy', (4*Bn-2)[16*i:16*i+16])
    np.save(f'/work/xid_{i}.npy', Xideal[16*i:16*i+16])
print("\neval stats: xp std", (4*Pn-2).std(), " xy std", (4*Yn-2).std(),
      " xy range", (4*Yn-2).min(), (4*Yn-2).max())
print("ideal-vs-xb resid rms:", np.sqrt(((Xideal-(4*Bn-2))**2).mean()))
