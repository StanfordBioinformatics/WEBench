# WHY: Same least-squares conv1-operator fit, using stride tricks to gather conv1 windows
# (stride 2, zero pad (1,2)) without fancy indexing errors.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

def A(n): return np.asarray(W[n], dtype=np.float64)
kb = A('cam_blur'); gn = A('cam_gain')[0]; gam = A('cam_gamma'); Mx = A('cam_mix'); s0, s1 = A('cam_noise')
W1 = A('conv1_w'); B1 = A('conv1_b')
src = {n: A(n) for n in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b',
        'conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']}

def camera(P, E):
    B = np.empty_like(P)
    for c in range(3):
        t = convolve1d(P[:,c], kb, axis=1, mode='mirror')
        B[:,c] = convolve1d(t, kb, axis=2, mode='mirror')
    U = 0.5 + gn*np.einsum('ij,njhw->nihw', Mx, B-0.5)
    V = np.clip(U + E*np.sqrt(s0**2 + s1**2*U), 0, 1)
    Y = 0.5*(2.0*V)**gam[None,:,None,None]
    return B, Y

def colored(rng, beta):
    wh = rng.normal(size=(64,64))
    F = np.fft.rfft2(wh)
    fy = np.fft.fftfreq(64)*64; fx = np.fft.rfftfreq(64)*64
    mag = 1.0/np.maximum(np.hypot(fy[:,None],fx[None,:]), 1.0)**beta
    f = np.fft.irfft2(F*mag, s=(64,64))
    return f/(f.std()+1e-12)

def gen_prior(n, rng, kind):
    out = np.zeros((n,3,64,64))
    for i in range(n):
        if kind=='bal': beta, tex, nedge = 1.0, (0.02,0.05), 3
        elif kind=='smo': beta, beta2, tex, nedge = 1.6, 1.9, (0.0,0.02), 2
        else: beta, beta2, tex, nedge = 0.8, 1.1, (0.04,0.11), 4
        lum = rng.uniform(0.2,0.8); sat = rng.uniform(0,0.5); hue = rng.uniform(0,2*np.pi)
        base = np.clip(lum + sat*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
        L = colored(rng, beta)*rng.uniform(0.08,0.25)
        for _ in range(nedge):
            sm = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(0.6,1.5))
            g = sm + sm.T
            L = L + 0.6*np.tanh(g/rng.uniform(0.3,1.0))*rng.uniform(-0.4,0.4)
        L = L - L.mean()
        sh = rng.uniform(*tex)
        texn = rng.normal(size=(64,64))*sh*(0.4+0.6*np.clip(np.abs(L),0,1))
        chans = []
        for c in range(3):
            cn = colored(rng, beta+0.3)*rng.uniform(0,0.06)
            chans.append(base[c] + L + texn + cn)
        out[i] = np.clip(np.stack(chans), 0, 1)
    return out

from numpy.lib.stride_tricks import sliding_window_view
def windows(X):
    # X [n,3,64,64] -> [n*1024, 45] (features ordered i,kh,kw) for conv1 grid
    Xp = np.pad(X, ((0,0),(0,0),(1,1),(2,2)))
    V = sliding_window_view(Xp, (3,5), axis=(2,3))     # [n,3,65,62,3,5]
    F = V[:, :, 1::2, 2::2]                            # stride 2 grid -> [n,3,32,32,3,5]
    F = F.transpose(0,2,3,1,4,5).reshape(-1,45)
    return F

def solve_ls(P, Y):
    D  = windows(4*Y-2)
    Dc = np.hstack([D, np.ones((D.shape[0],1))])
    Fp = windows(4*P-2)
    Zt = np.tile(B1, (D.shape[0],1))
    for kh in range(3):
        for kw in range(5):
            col = Fp[:, [i*15+kh*5+kw for i in range(3)]]
            Zt = Zt + col @ W1[:, :, kh, kw].T
    C = Dc.T @ Dc; Dd = Dc.T @ Zt
    Th = np.linalg.solve(C, Dd)
    w = Th[:45].reshape(3,3,5,32).transpose(3,0,1,2)
    b = Th[45]
    r = (Dc @ Th) - Zt
    return w, b, np.sqrt((r**2).mean()), Zt.std()

cands = {}
for kind in ['bal','smo','fur']:
    rng = np.random.default_rng(999 + (0 if kind=='bal' else 1 if kind=='smo' else 2))
    P = gen_prior(256, rng, kind)
    E = rng.normal(size=P.shape)
    B, Y = camera(P.copy(), E)
    w, b, res, zstd = solve_ls(P, Y)
    cands[kind] = (w,b)
    np.savez(f'/work/ls_{kind}.npz', **{**src, 'conv1_w': w.astype(np.float64), 'conv1_b': b.astype(np.float64)})
    print(f"prior {kind}: resid rms {res:.4f} (target std {zstd:.4f}, ratio {res/zstd:.3f}) "
          f"w absmax {np.abs(w).max():.2f} b absmax {np.abs(b).max():.2f}")

wb, bb = cands['bal']
print("\nLS conv1 out0 (rows=i, cols=(kh,kw) flattened):")
print(np.round(wb[0].reshape(3,15),3))
print("source conv1 out0:")
print(np.round(W1[0].reshape(3,15),3))
print("\ncenter-tap (kh=1,kw=2) channel map (mean over out):")
print(np.round(wb[:, :, 1, 2].mean(0),3))
print("tap-sum (mean over out):\n", np.round(wb.sum(axis=(2,3)).mean(0),3))
