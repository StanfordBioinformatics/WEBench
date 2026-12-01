# WHY: Solve one pooled least-squares conv1-operator fit over a broad stated prior ensemble
# (6 priors x 256 photos each, incl. a structured centered-subject 'pet' prior), accumulating
# 46x46 normal equations. Target remains conv1_w applied to the photograph (weight-derived
# linear operator), design = 3x5 window of the camera image + constant. This is the MMSE
# plug-in inverse of the stated camera, robust to prior misspecification.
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
    return Y

def colored(rng, beta):
    wh = rng.normal(size=(64,64))
    F = np.fft.rfft2(wh)
    fy = np.fft.fftfreq(64)*64; fx = np.fft.rfftfreq(64)*64
    mag = 1.0/np.maximum(np.hypot(fy[:,None],fx[None,:]), 1.0)**beta
    f = np.fft.irfft2(F*mag, s=(64,64))
    return f/(f.std()+1e-12)

def base_scene(rng, lum_lo, lum_hi, sat_hi, beta, tex_rng, nedge):
    lum = rng.uniform(lum_lo, lum_hi); sat = rng.uniform(0, sat_hi); hue = rng.uniform(0, 2*np.pi)
    base = np.clip(lum + sat*np.cos(hue + np.array([0.0,2.2,4.4])), 0.02, 0.98)
    L = colored(rng, beta)*rng.uniform(0.08,0.25)
    for _ in range(nedge):
        sm = gaussian_filter(rng.normal(size=(64,64)), rng.uniform(0.6,1.5))
        L = L + 0.6*np.tanh((sm+sm.T)/rng.uniform(0.3,1.0))*rng.uniform(-0.4,0.4)
    L = L - L.mean()
    sh = rng.uniform(*tex_rng)
    texn = rng.normal(size=(64,64))*sh*(0.4+0.6*np.clip(np.abs(L),0,1))
    return base, L, texn

def gen_prior(n, rng, kind):
    out = np.zeros((n,3,64,64))
    for i in range(n):
        if kind=='bal':  base,L,texn = base_scene(rng,0.2,0.8,0.5,1.0,(0.02,0.05),3)
        elif kind=='smo': base,L,texn = base_scene(rng,0.25,0.75,0.35,1.6,(0.0,0.02),2)
        elif kind=='fur': base,L,texn = base_scene(rng,0.2,0.8,0.5,0.8,(0.04,0.11),4)
        elif kind=='hitex': base,L,texn = base_scene(rng,0.15,0.9,0.6,0.6,(0.06,0.14),4)
        elif kind=='wide': base,L,texn = base_scene(rng,0.1,0.95,0.6,1.2,(0.0,0.08),3)
        else:  # 'pet': structured centered subject + background, fur streak texture
            lum = rng.uniform(0.15,0.9)
            bgbase = np.clip(lum + rng.uniform(-0.25,0.25), 0.03, 0.97)
            subbase = np.clip(lum + rng.uniform(-0.4,0.4), 0.03, 0.97)
            yy, xx = np.mgrid[0:64,0:64]
            cy, cx = 32+rng.uniform(-4,4), 32+rng.uniform(-4,4)
            ry, rx = rng.uniform(14,26), rng.uniform(14,26)
            th = rng.uniform(0,np.pi)
            Xr = (xx-cx)*np.cos(th)+(yy-cy)*np.sin(th); Yr = -(xx-cx)*np.sin(th)+(yy-cy)*np.cos(th)
            mask = ((Xr/rx)**2 + (Yr/ry)**2) < 1.0
            mask = gaussian_filter(mask.astype(float), rng.uniform(1,2.5))
            bg = bgbase + colored(rng,1.3)*rng.uniform(0.03,0.12)
            sub = subbase + colored(rng,1.0)*rng.uniform(0.05,0.18)
            streak = gaussian_filter(rng.normal(size=(64,64)), (rng.uniform(0.3,0.8), rng.uniform(2,5)))
            streak = streak/np.maximum(streak.std(),1e-6)*rng.uniform(0.02,0.09)
            img = bg*(1-mask) + (sub+streak)*mask
            chans=[]
            for c in range(3):
                chans.append(img + colored(rng,1.4)*rng.uniform(0,0.05) + rng.normal()*0.0)
            out[i] = np.clip(np.stack(chans),0,1); continue
        chans = []
        for c in range(3):
            cn = colored(rng, 1.3)*rng.uniform(0,0.06)
            chans.append(base[c] + L + texn + cn)
        out[i] = np.clip(np.stack(chans), 0, 1)
    return out

from numpy.lib.stride_tricks import sliding_window_view
def windows(X):
    Xp = np.pad(X, ((0,0),(0,0),(1,1),(2,2)))
    V = sliding_window_view(Xp, (3,5), axis=(2,3))
    F = V[:, :, 1::2, 2::2].transpose(0,2,3,1,4,5).reshape(-1,45)
    return F

def target_Z(Fp):
    Zt = np.tile(B1, (Fp.shape[0],1))
    for kh in range(3):
        for kw in range(5):
            col = Fp[:, [i*15+kh*5+kw for i in range(3)]]
            Zt = Zt + col @ W1[:, :, kh, kw].T
    return Zt

C_acc = np.zeros((46,46)); D_acc = np.zeros((46,32))
sols = {}
for kind in ['bal','smo','fur','hitex','wide','pet']:
    rng = np.random.default_rng(4242 + (['bal','smo','fur','hitex','wide','pet'].index(kind)))
    P = gen_prior(256, rng, kind)
    E = rng.normal(size=P.shape)
    Y = camera(P.copy(), E)
    D  = windows(4*Y-2)
    Dc = np.hstack([D, np.ones((D.shape[0],1))])
    Fp = windows(4*P-2)
    Zt = target_Z(Fp)
    C_acc += Dc.T@Dc; D_acc += Dc.T@Zt
    # per-prior solution for spread analysis
    Th = np.linalg.solve(Dc.T@Dc, Dc.T@Zt)
    sols[kind] = Th
    r = (Dc@Th)-Zt
    print(f"{kind}: resid rms {np.sqrt((r**2).mean()):.4f} target std {Zt.std():.4f}")

Th = np.linalg.solve(C_acc, D_acc)
w = Th[:45].reshape(3,3,5,32).transpose(3,0,1,2); b = Th[45]
np.savez('/work/pool.npz', **{**src, 'conv1_w': w.astype(np.float64), 'conv1_b': b.astype(np.float64)})
print("\npooled fit saved; w absmax %.2f b absmax %.2f" % (np.abs(w).max(), np.abs(b).max()))

Ws = np.stack([sols[k][:45] for k in sols])
print("spread of per-prior solutions (std across priors / mean norm):",
      np.round((Ws.std(0).mean()/np.abs(Ws).mean()),3))
print("pairwise |w_i - w_j| / |w_pool| for a few pairs:")
ks = list(sols)
ref = np.linalg.norm(w)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        di = np.linalg.norm(sols[ks[i]][:45]-sols[ks[j]][:45])
        if (i,j) in [(0,1),(0,2),(2,5),(4,5),(0,5)]:
            print(f"  {ks[i]} vs {ks[j]}: {di/ref:.3f}")

# also a structured eval set (fresh seed) with more breed-like layout, for paired comparisons
rng = np.random.default_rng(31337)
PS = gen_prior(32, rng, 'pet')
ES = rng.normal(size=PS.shape)
YS = camera(PS.copy(), ES)
np.save('/work/xpS_0.npy', (4*PS-2)[0:16]);  np.save('/work/xpS_1.npy', (4*PS-2)[16:32])
np.save('/work/xyS_0.npy', (4*YS-2)[0:16]);  np.save('/work/xyS_1.npy', (4*YS-2)[16:32])
np.save('/work/PS.npy', PS)
print("structured eval set saved; photo std %.3f" % (4*PS-2).std())
